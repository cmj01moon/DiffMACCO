"""One OpenCLIP v2.24 adapter, identical for OpenAI and MACCO initialization.

Official OpenCLIP is an architecture dependency only. No weight downloading.
Custom masked attention uses the same existing block parameters as global/CSS.
"""
import math
import zipfile
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from ..utils.config import checked_path, file_fingerprint
from ..models.attention import gated_attention_weights


def load_state_file(path):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            scripted = any(n.endswith("/constants.pkl") for n in archive.namelist())
        if scripted:
            return torch.jit.load(str(path), map_location="cpu").state_dict()
    obj = torch.load(path, map_location="cpu", weights_only=True)
    for wrapper in ("state_dict", "model"):
        if isinstance(obj, dict) and wrapper in obj and isinstance(obj[wrapper], dict):
            obj = obj[wrapper]
    if not isinstance(obj, dict):
        raise ValueError("Checkpoint must contain a state dictionary")
    return obj


def strict_load(model, state, ignored_prefixes=()):
    clean, ignored = {}, []
    for key, value in state.items():
        name = key.removeprefix("module.")
        if name in ("input_resolution", "context_length", "vocab_size"):
            ignored.append(name)  # known OpenAI TorchScript scalar metadata
            continue
        if any(name.startswith(prefix) for prefix in ignored_prefixes):
            ignored.append(name)
            continue
        if name in clean:
            raise ValueError("Duplicate normalized checkpoint key: " + name)
        clean[name] = value
    expected = model.state_dict()
    missing = sorted(set(expected) - set(clean))
    unexpected = sorted(set(clean) - set(expected))
    mismatched = {k: (tuple(clean[k].shape), tuple(expected[k].shape))
                  for k in clean.keys() & expected.keys() if clean[k].shape != expected[k].shape}
    if missing or unexpected or mismatched:
        raise ValueError(f"Checkpoint mismatch: missing_keys={missing}, unexpected_keys={unexpected}, shapes={mismatched}")
    model.load_state_dict(clean, strict=True)
    return {"missing_keys": [], "unexpected_keys": [], "explicitly_ignored": ignored}


def architecture(model):
    visual = model.visual
    return {"image_size": tuple(visual.image_size), "patch_size": tuple(visual.conv1.kernel_size),
            "visual_depth": len(visual.transformer.resblocks), "visual_width": visual.conv1.out_channels,
            "text_depth": len(model.transformer.resblocks), "text_width": model.token_embedding.embedding_dim,
            "visual_position": tuple(visual.positional_embedding.shape),
            "text_position": tuple(model.positional_embedding.shape),
            "visual_projection": tuple(visual.proj.shape), "text_projection": tuple(model.text_projection.shape)}


def validate_architecture(model):
    actual = architecture(model)
    expected = {"image_size": (224, 224), "patch_size": (14, 14), "visual_depth": 24,
                "visual_width": 1024, "text_depth": 12, "text_width": 768,
                "visual_position": (257, 1024), "text_position": (77, 768),
                "visual_projection": (1024, 768), "text_projection": (768, 768)}
    if actual != expected:
        raise ValueError(f"Expected CLIP ViT-L/14 architecture: {expected}; got {actual}")
    return actual


def configure_finetuning(model, scope):
    model.requires_grad_(False)
    # SOURCE_CONSISTENT_INTERPRETATION: choose LAST 12 visual blocks.
    for transformer, count in ((model.visual.transformer, scope["visual_blocks"]),
                               (model.transformer, scope["text_blocks"])):
        if not 0 <= count <= len(transformer.resblocks):
            raise ValueError("Fine-tuning block count out of range")
        for index, block in enumerate(transformer.resblocks):
            block.requires_grad_(index >= len(transformer.resblocks) - count)
    # IMPLEMENTATION_CHOICE: all non-block parameters frozen by default.
    for name, parameter in (("visual_final_ln", model.visual.ln_post),
                            ("text_final_ln", model.ln_final),
                            ("visual_projection", model.visual.proj),
                            ("text_projection", model.text_projection),
                            ("logit_scale", model.logit_scale)):
        parameter.requires_grad_(scope[name])


def masked_block(block, x, key_keep):
    """Batch-first Eq10 attention with visibility gates at EVERY layer."""
    norm = block.ln_1(x)
    attn = block.attn
    q, k, v = F.linear(norm, attn.in_proj_weight, attn.in_proj_bias).chunk(3, dim=-1)
    batch, length, width = q.shape
    heads, dim = attn.num_heads, width // attn.num_heads
    q, k, v = [t.reshape(batch, length, heads, dim).transpose(1, 2) for t in (q, k, v)]
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(dim)
    probabilities = gated_attention_weights(scores, key_keep)
    context = (probabilities @ v).transpose(1, 2).reshape(batch, length, width)
    x = x + block.ls_1(attn.out_proj(context))
    return x + block.ls_2(block.mlp(block.ln_2(x)))


class CLIPL14(nn.Module):
    grid, embedding_dim = 16, 768

    def __init__(self, model, tokenizer, preprocess, provenance, grad_checkpointing=False):
        super().__init__()
        self.clip, self.tokenizer, self.preprocess = model, tokenizer, preprocess
        self.provenance = provenance
        # Memory-only option: recomputes the identical block forward during
        # backward. Non-reentrant so blocks whose INPUT comes from frozen
        # layers (visual 12-23, all text blocks) still receive parameter grads.
        self.grad_checkpointing = grad_checkpointing

    def _run(self, function, *args):
        if self.grad_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(function, *args, use_reentrant=False)
        return function(*args)

    def image_tokens(self, images):
        visual = self.clip.visual
        patches = visual.conv1(images).flatten(2).transpose(1, 2)
        cls = visual.class_embedding[None, None].expand(len(images), 1, -1)
        return torch.cat((cls, patches), dim=1) + visual.positional_embedding[None]

    def encode_tokens(self, tokens, key_keep=None):
        visual = self.clip.visual
        x = visual.ln_pre(tokens)
        if key_keep is None:
            x = x.transpose(0, 1)
            for block in visual.transformer.resblocks:
                x = self._run(block, x)
            x = x.transpose(0, 1)
        else:
            for block in visual.transformer.resblocks:
                # Do not use no_grad for frozen blocks: mask gradients must survive.
                x = self._run(masked_block, block, x, key_keep)
        return visual.ln_post(x[:, 0]) @ visual.proj

    def encode_image(self, images):
        return self.encode_tokens(self.image_tokens(images))

    def encode_text(self, tokens):
        if not (self.grad_checkpointing and self.training and torch.is_grad_enabled()):
            return self.clip.encode_text(tokens, normalize=False)
        # Same computation as OpenCLIP v2.24 CLIP.encode_text, block-checkpointed.
        clip = self.clip
        x = clip.token_embedding(tokens) + clip.positional_embedding
        x = x.permute(1, 0, 2)
        for block in clip.transformer.resblocks:
            x = checkpoint(block, x, None, None, clip.attn_mask, use_reentrant=False)
        x = clip.ln_final(x.permute(1, 0, 2))
        x = x[torch.arange(x.shape[0], device=x.device), tokens.argmax(dim=-1)]
        return x @ clip.text_projection


def build_backbone(config):
    spec = config["backbone"]
    if not spec["checkpoint"]:
        raise FileNotFoundError("Provide an existing OpenAI ViT-L/14 checkpoint via --base-checkpoint; automatic download is disabled")
    path = checked_path(spec["checkpoint"], config["runtime"]["allow_server_paths"])
    if not path.is_file():
        raise FileNotFoundError(f"Missing {spec['source']} ViT-L/14 checkpoint: {path}")
    digest = file_fingerprint(path, config["runtime"]["allow_server_paths"])
    if spec["sha256"] and digest != spec["sha256"]:
        raise ValueError("Base checkpoint SHA256 mismatch")
    import open_clip
    # QuickGELU matches OpenAI initialization; both variants MUST use it.
    model = open_clip.create_model("ViT-L-14", pretrained=None, force_quick_gelu=True, device="cpu")
    validate_architecture(model)
    report = strict_load(model, load_state_file(path), spec["ignored_checkpoint_prefixes"])
    configure_finetuning(model, config["finetune"])
    from open_clip.transform import image_transform
    preprocess = image_transform(224, is_train=False,
                                 mean=(0.48145466, 0.4578275, 0.40821073),
                                 std=(0.26862954, 0.26130258, 0.27577711))
    return CLIPL14(model, open_clip.get_tokenizer("ViT-L-14"), preprocess,
                   {"source": spec["source"], "base_sha256": digest,
                    "checkpoint": str(path), "load_report": report},
                   grad_checkpointing=config["training"].get("gradient_checkpointing", False))
