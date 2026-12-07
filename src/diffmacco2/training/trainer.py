import json
import torch
from torch.utils.data import DataLoader
from ..backbones.clip_l14 import build_backbone
from ..data.cc3m import CC3MDataset, collate_cc3m
from ..data.phrases import PhraseCache
from ..models.diffcomp import DiffComp
from ..utils.config import checked_path, file_fingerprint, validate_config
from ..utils.seed import seed_all
from ..utils.temperature import scheduled_tau
from ..utils.diagnostics import parameter_report, validate_optimizer, gradient_norms
from ..utils.checkpoint import save_checkpoint, resume_checkpoint


def train(config, resume=None, smoke_steps=None):
    validate_config(config)
    allow = config["runtime"]["allow_server_paths"]
    manifest = checked_path(config["data"]["manifest"], allow)
    out = checked_path(config["runtime"]["output_dir"], allow)
    if not resume and any((out / name).exists() for name in ("metrics.jsonl", "last.pt")):
        raise FileExistsError("Output already contains a run; use --resume or a fresh --output-dir")
    device = config["runtime"]["device"]
    seed_all(config["training"]["seed"], cuda=device.startswith("cuda"))
    backbone = build_backbone(config)
    phrases = PhraseCache(config["data"]["phrases"], manifest, allow)
    dataset = CC3MDataset(manifest, backbone.preprocess, phrase_cache=phrases, allow_server_paths=allow)
    # Validate mappings and zero-phrase failures before the first optimizer step.
    for row in dataset.records:
        phrases.get(row)
    generator = torch.Generator().manual_seed(config["training"]["seed"])
    loader = DataLoader(dataset, batch_size=config["training"]["batch_size"], shuffle=True,
                        num_workers=config["data"]["workers"], collate_fn=collate_cc3m,
                        generator=generator, drop_last=config["training"]["drop_last"])
    if not len(loader):
        raise ValueError("Dataset smaller than one training batch")
    model = DiffComp(backbone, config).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=config["training"]["lr"], weight_decay=config["training"]["weight_decay"])
    validate_optimizer(model, optimizer)
    manifest_hash = file_fingerprint(manifest, allow)
    epoch_start, step = 0, 0
    if resume:
        if smoke_steps:
            raise ValueError("Smoke mode cannot resume")
        epoch_start, step = resume_checkpoint(resume, model, optimizer, config, len(dataset), manifest_hash, generator,
                                               phrase_provenance=phrases.provenance)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out / "parameters.json").write_text(json.dumps(parameter_report(model), indent=2), encoding="utf-8")
    total_steps = config["training"]["epochs"] * len(loader)
    schedule = {k: v for k, v in config["temperature"].items() if k != "shared"}
    with (out / "metrics.jsonl").open("a", encoding="utf-8") as log:
        for epoch in range(epoch_start, config["training"]["epochs"]):
            model.train()
            for batch in loader:
                if len(batch["images"]) < 2:
                    raise ValueError("A singleton batch has no in-batch negatives; use drop_last")
                tau = scheduled_tau(step / max(total_steps - 1, 1), **schedule)
                optimizer.zero_grad(set_to_none=True)
                losses = model.forward_train(batch["images"].to(device), batch["captions"], batch["phrases"], tau)
                losses["L_total"].backward()
                norms = gradient_norms(model)
                optimizer.step()
                step += 1
                record = {"epoch": epoch, "global_step": step, "tau": tau,
                          **{k: v.detach().item() for k, v in losses.items()}, "gradient_norms": norms}
                log.write(json.dumps(record, allow_nan=False) + "\n")
                log.flush()
                if smoke_steps and step >= smoke_steps:
                    # No misleading epoch-complete resume file for partial smoke runs.
                    return {"smoke_only": True, "steps": step}
            save_checkpoint(out / "last.pt", model, optimizer, config, epoch, step,
                            len(dataset), manifest_hash, generator, phrase_provenance=phrases.provenance)
    return {"epochs": config["training"]["epochs"], "steps": step}
