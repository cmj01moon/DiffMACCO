import random
import torch
from .config import fingerprint, checked_path


def save_checkpoint(path, model, optimizer, config, epoch, global_step,
                    dataset_count, manifest_sha256, loader_generator, scaler=None, *, phrase_provenance):
    if not phrase_provenance or not all(k in phrase_provenance for k in ("sha256", "parser", "manifest_sha256", "schema")):
        raise ValueError("Checkpoint requires phrase cache provenance")
    path = checked_path(path, config["runtime"]["allow_server_paths"])
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema": 2, "epoch": epoch, "global_step": global_step,
               "model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "scaler": scaler.state_dict() if scaler else None,
               "config": config, "config_sha256": fingerprint(config),
               "backbone": model.backbone.provenance,
               "dataset_manifest": config["data"]["manifest"], "dataset_count": dataset_count,
               "manifest_sha256": manifest_sha256, "seed": config["training"]["seed"],
               "css": config["css"], "psm": config["psm"], "dac": config["dac"],
               "temperature": config["temperature"], "finetune": config["finetune"],
               "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
               "loader_rng": loader_generator.get_state()}
    payload["phrase_cache"] = phrase_provenance
    if config["runtime"]["device"].startswith("cuda"):
        payload["cuda_rng"] = torch.cuda.get_rng_state_all()
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def read_checkpoint(path, allow_server_paths=False):
    data = torch.load(checked_path(path, allow_server_paths), map_location="cpu", weights_only=True)
    if data["schema"] not in (1, 2) or fingerprint(data["config"]) != data["config_sha256"]:
        raise ValueError("Checkpoint schema/config fingerprint invalid")
    return data


def resume_checkpoint(path, model, optimizer, config, dataset_count, manifest_sha256,
                      loader_generator, scaler=None, *, phrase_provenance):
    data = read_checkpoint(path, config["runtime"]["allow_server_paths"])
    if data["schema"] != 2 or "phrase_cache" not in data:
        raise ValueError("Legacy checkpoint lacks phrase provenance; audited resume is unavailable")
    if not phrase_provenance or data["phrase_cache"] != phrase_provenance:
        raise ValueError("Resume phrase cache content/parser provenance mismatch")
    if data["config_sha256"] != fingerprint(config):
        raise ValueError("Resume config mismatch (including seed, paths, and epoch budget)")
    if data["dataset_count"] != dataset_count or data["manifest_sha256"] != manifest_sha256:
        raise ValueError("Resume dataset mismatch")
    if data["backbone"] != model.backbone.provenance:
        raise ValueError("Resume backbone provenance mismatch")
    model.load_state_dict(data["model"], strict=True)
    optimizer.load_state_dict(data["optimizer"])
    if scaler is not None and data["scaler"] is not None:
        scaler.load_state_dict(data["scaler"])
    torch.set_rng_state(data["torch_rng"])
    random.setstate(data["python_rng"])
    loader_generator.set_state(data["loader_rng"])
    if "cuda_rng" in data:
        torch.cuda.set_rng_state_all(data["cuda_rng"])
    return data["epoch"] + 1, data["global_step"]
