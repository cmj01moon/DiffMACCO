"""Loading never dereferences any path appearing inside a configuration."""
import copy
import hashlib
import json
import math
from pathlib import Path


# Fixed, fingerprinted choices, NOT claimed to be author-code verified.
# Changing a label alone must never pretend to select a different algorithm.
PAPER_CHOICES = {
    "slerp_features": "raw",
    "slerp_parallel": "linear_limit",
    "slerp_antipodal": "error_interior",
    "slerp_eps": 1e-6,
    "mask_backward": "continuous_key_gate_then_st_gumbel",
    "mask_class": "first_is_removed",
    "dac_maximum": "preserved_only",
    "empty_preserved": "global_only",
    "empty_removed": "zero_difference_loss",
    "set_membership_backward": "st_weighted_quotient_clamp_count_at_one",
    "loss_batch_reduction": "per_sample_mean",
    "salient_argmax": "first_tie_no_gradient",
    "visual_ft_location": "last_blocks",
    "target_features": "no_stop_gradient",
    "phrase_spans": "nested_np_vp_pp_exact_text_deduplicated",
}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                    separators=(",", ":")).encode()).hexdigest()


def checked_path(value, allow_server_paths=False):
    # Check strings BEFORE any filesystem call, including exists()/resolve().
    text = str(value).replace("\\", "/")
    if text.startswith(("/data/", "/local_datasets/")) and not allow_server_paths:
        raise PermissionError("Server path disabled in local mode: " + text)
    return Path(value)


def file_fingerprint(path, allow_server_paths=False):
    h = hashlib.sha256()
    with checked_path(path, allow_server_paths).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_config(path):
    text = checked_path(path).read_text(encoding="utf-8")
    # Shipped configs use JSON, a YAML 1.2 subset, for dependency-free auditing.
    try:
        config = json.loads(text)
    except json.JSONDecodeError:
        import yaml
        config = yaml.safe_load(text)
    validate_config(config)
    return config


def validate_config(c):
    if c.get("implementation_revision") != 3:
        raise ValueError("Require implementation_revision=3 (raw-feature Slerp); legacy configs cannot silently resume/evaluate")
    if c.get("paper_choices") != PAPER_CHOICES:
        raise ValueError("paper_choices must match the audited implementation; changing labels does not implement an ablation")
    if c["backbone"]["architecture"] != "ViT-L-14":
        raise ValueError("Only ViT-L-14 is supported")
    if c["backbone"]["source"] not in ("clip", "macco"):
        raise ValueError("Unknown backbone source")
    if c["finetune"]["visual_blocks"] != 12 or c["finetune"]["text_blocks"] != 12:
        raise ValueError("Default reproduction requires visual FT12/text FT12")
    if c["css"]["size"] != 4 or c["css"]["chunk_size"] < 1:
        raise ValueError("L/14 reproduction requires CSS size 4 and positive chunk size")
    for value in (c["psm"]["rho"], c["dac"]["rho_base"], c["dac"]["phi"]):
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Ratios must be finite and in [0,1]")
    t = c["training"]
    if t["optimizer"] != "AdamW" or t["batch_size"] < 2 or t["epochs"] < 1:
        raise ValueError("Require AdamW, batch_size >= 2, epochs >= 1")
    if not math.isfinite(t["lr"]) or t["lr"] <= 0 or not math.isfinite(t["weight_decay"]) or t["weight_decay"] < 0:
        raise ValueError("Invalid optimizer settings")
    if c["evaluation"]["batch_size"] < 1 or c["evaluation"]["query_chunk_size"] < 1 or c["data"]["workers"] < 0:
        raise ValueError("Invalid loader/chunk size")
    if t["amp"]:
        raise ValueError("AMP not enabled in this reproduction; implement and audit an ablation first")
    if not isinstance(t["gradient_checkpointing"], bool):
        raise ValueError("gradient_checkpointing must be boolean (memory-only; same math)")
    if c["finetune"]["logit_scale"]:
        raise ValueError("logit_scale is unused by Eq18 scheduled tau; keep frozen")
    if not c["temperature"]["shared"]:
        raise ValueError("Separate temperatures require an explicit ablation implementation")
    from .temperature import scheduled_tau
    scheduled_tau(0, **{k: v for k, v in c["temperature"].items() if k != "shared"})


def assert_config_parity(a, b):
    a, b = copy.deepcopy(a), copy.deepcopy(b)
    for c in (a, b):
        for key in ("source", "checkpoint", "identifier", "sha256", "ignored_checkpoint_prefixes"):
            c["backbone"].pop(key, None)
        # Output locations may differ; data/cache paths, device and all method
        # settings still have to match. Resume uses the FULL fingerprint.
        c["runtime"].pop("output_dir", None)
    if a != b:
        raise ValueError("CONTROL/EXPERIMENT differ beyond backbone initialization")
