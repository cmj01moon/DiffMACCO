import importlib.util
import tempfile
from pathlib import Path
import conftest

ROOT = conftest.ROOT
TORCH = importlib.util.find_spec("torch") is not None
PIL = importlib.util.find_spec("PIL") is not None
EVIDENCE = {}


def tempdir():
    path = ROOT / "work" / "fixtures"
    path.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=path)


def config():
    from diffmacco2.utils.config import load_config
    return load_config(ROOT / "configs" / "diffcomp_clip_l14.yaml")


if TORCH:
    import torch
    from torch import nn
    from diffmacco2.backbones.clip_l14 import CLIPL14

    class Block(nn.Module):
        def __init__(self, width=8):
            super().__init__()
            self.ln_1, self.ln_2 = nn.LayerNorm(width), nn.LayerNorm(width)
            self.ls_1, self.ls_2 = nn.Identity(), nn.Identity()
            self.attn = nn.MultiheadAttention(width, 2, dropout=0)
            self.mlp = nn.Sequential(nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width))

        def forward(self, x):
            norm = self.ln_1(x)
            x = x + self.attn(norm, norm, norm, need_weights=False)[0]
            return x + self.mlp(self.ln_2(x))

    class Transformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.resblocks = nn.ModuleList([Block(), Block()])

        def forward(self, x):
            for block in self.resblocks:
                x = block(x)
            return x

    class TinyClip(nn.Module):
        def __init__(self):
            super().__init__()
            visual = nn.Module()
            visual.image_size = (8, 8)
            visual.conv1 = nn.Conv2d(3, 8, 2, 2, bias=False)
            visual.class_embedding = nn.Parameter(torch.randn(8))
            visual.positional_embedding = nn.Parameter(torch.randn(17, 8))
            visual.ln_pre, visual.ln_post = nn.LayerNorm(8), nn.LayerNorm(8)
            visual.proj = nn.Parameter(torch.randn(8, 8))
            visual.transformer = Transformer()
            self.visual = visual
            self.token_embedding = nn.Embedding(32, 8)
            self.positional_embedding = nn.Parameter(torch.randn(4, 8))
            self.transformer = Transformer()
            self.ln_final = nn.LayerNorm(8)
            self.text_projection = nn.Parameter(torch.randn(8, 8))
            self.logit_scale = nn.Parameter(torch.tensor(1.0))

        def encode_text(self, tokens, normalize=False):
            x = self.token_embedding(tokens) + self.positional_embedding
            x = self.transformer(x.transpose(0, 1)).transpose(0, 1)
            return self.ln_final(x.mean(1)) @ self.text_projection

    def tokenizer(texts):
        return torch.tensor([[(sum(map(ord, text)) + j) % 32 for j in range(4)] for text in texts])

    def tiny_backbone():
        backbone = CLIPL14(TinyClip(), tokenizer, lambda x: x,
                           {"source": "synthetic", "base_sha256": "fixture", "checkpoint": "fixture", "load_report": {}})
        backbone.grid, backbone.embedding_dim = 4, 8
        return backbone

    def tiny_model():
        from diffmacco2.models.diffcomp import DiffComp
        c = config()
        c["css"]["size"] = 2
        return DiffComp(tiny_backbone(), c)
