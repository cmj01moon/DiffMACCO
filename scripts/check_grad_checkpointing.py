"""GPU check: gradient checkpointing changes memory only, not losses or gradients.

Runs one real training batch twice from the same weights and RNG state, with
checkpointing off and on, and compares every loss and parameter gradient.
"""
import _bootstrap  # noqa: F401
import argparse
import json
import torch
from torch.utils.data import DataLoader


def run(config, batch, seed):
    from diffmacco2.backbones.clip_l14 import build_backbone
    from diffmacco2.models.diffcomp import DiffComp
    model = DiffComp(build_backbone(config), config).to("cuda").train()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()
    losses = model.forward_train(batch["images"].cuda(), batch["captions"], batch["phrases"], 1.0)
    losses["L_total"].backward()
    grads = {n: p.grad.detach().double().cpu() for n, p in model.named_parameters() if p.grad is not None}
    peak = torch.cuda.max_memory_allocated() / 2**30
    out = ({k: v.item() for k, v in losses.items()}, grads, peak)
    del model, losses
    torch.cuda.empty_cache()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    from diffmacco2.utils.config import load_config
    from diffmacco2.backbones.clip_l14 import build_backbone
    from diffmacco2.data.cc3m import CC3MDataset, collate_cc3m
    from diffmacco2.data.phrases import PhraseCache
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    c = load_config(a.config)
    c["runtime"]["allow_server_paths"] = True
    pre = build_backbone(c).preprocess
    phrases = PhraseCache(c["data"]["phrases"], c["data"]["manifest"], True)
    data = CC3MDataset(c["data"]["manifest"], pre, phrase_cache=phrases, allow_server_paths=True)
    batch = next(iter(DataLoader(data, batch_size=a.batch_size, collate_fn=collate_cc3m)))
    results = {}
    for flag in (False, True):
        c["training"]["gradient_checkpointing"] = flag
        results[flag] = run(c, batch, 1234)
    (l0, g0, m0), (l1, g1, m1) = results[False], results[True]
    if set(g0) != set(g1):
        raise SystemExit(f"Different parameters received gradients: {sorted(set(g0) ^ set(g1))[:10]}")
    rel = max(((g0[k] - g1[k]).norm() / g0[k].norm().clamp_min(1e-30)).item() for k in g0)
    loss_diff = max(abs(l0[k] - l1[k]) for k in l0)
    report = {"losses_off": l0, "losses_on": l1, "max_loss_abs_diff": loss_diff,
              "max_grad_rel_diff": rel, "params_with_grad": len(g0),
              "peak_gib_off": m0, "peak_gib_on": m1, "batch_size": a.batch_size,
              "pass": loss_diff < 1e-5 and rel < 1e-4}
    with open(a.output, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    if not report["pass"]:
        raise SystemExit("Gradient checkpointing changed the computation")


if __name__ == "__main__":
    main()
