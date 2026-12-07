import math
import torch


def parameter_report(model):
    named = list(model.named_parameters())
    groups = {"visual": [], "text": []}
    for kind, prefix in (("visual", "backbone.clip.visual.transformer.resblocks."),
                          ("text", "backbone.clip.transformer.resblocks.")):
        groups[kind] = sorted({int(n[len(prefix):].split(".")[0]) for n, p in named
                               if n.startswith(prefix) and p.requires_grad})
    return {"trainable": sum(p.numel() for _, p in named if p.requires_grad),
            "frozen": sum(p.numel() for _, p in named if not p.requires_grad),
            "visual_blocks": groups["visual"], "text_blocks": groups["text"]}


def validate_optimizer(model, optimizer):
    actual = [p for g in optimizer.param_groups for p in g["params"]]
    ids = [id(p) for p in actual]
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    if len(ids) != len(set(ids)) or set(ids) != expected:
        raise ValueError("Optimizer has duplicate, frozen, or missing trainable parameters")


def gradient_norms(model):
    # Loss scalar magnitudes do NOT establish gradient dominance.
    totals = {"total": 0.0, "visual": 0.0, "text": 0.0, "psm": 0.0}
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        value = p.grad.detach().float().square().sum().item()
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite gradient: " + name)
        totals["total"] += value
        for group, prefix in (("visual", "backbone.clip.visual.transformer.resblocks."),
                               ("text", "backbone.clip.transformer.resblocks."), ("psm", "psm.")):
            if name.startswith(prefix):
                totals[group] += value
    return {k: v ** 0.5 for k, v in totals.items()}


def snapshot_trainable(model):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def parameter_drift(model, initial):
    delta, base = 0.0, 0.0
    for name, p in model.named_parameters():
        if name in initial:
            delta += (p.detach().cpu() - initial[name]).double().square().sum().item()
            base += initial[name].double().square().sum().item()
    return math.sqrt(delta / max(base, 1e-30))


def representation_drift(initial, current):
    return torch.nn.functional.cosine_similarity(initial, current, dim=-1).mean().item()
