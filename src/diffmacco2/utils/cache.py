import torch
from .config import checked_path

REQUIRED = {"benchmark", "backbone_type", "base_checkpoint_fingerprint",
            "trained_checkpoint_fingerprint", "embedding_dimension", "config_fingerprint",
            "gallery_fingerprint", "split"}


def validate_metadata(metadata):
    if not REQUIRED <= metadata.keys() or any(metadata[k] is None for k in REQUIRED):
        raise ValueError("Incomplete gallery provenance")


def save_cache(path, ids, embeddings, metadata, allow_server_paths=False):
    validate_metadata(metadata)
    if len(set(ids)) != len(ids) or embeddings.shape != (len(ids), metadata["embedding_dimension"]):
        raise ValueError("Gallery IDs/embedding shape invalid")
    if not torch.isfinite(embeddings).all():
        raise ValueError("Nonfinite gallery embeddings")
    path = checked_path(path, allow_server_paths)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"metadata": metadata, "ids": ids, "embeddings": embeddings.detach().cpu()}, path)


def load_cache(path, expected, allow_server_paths=False):
    validate_metadata(expected)
    data = torch.load(checked_path(path, allow_server_paths), map_location="cpu", weights_only=True)
    if data["metadata"] != expected:
        raise ValueError("Gallery cache provenance mismatch")
    if len(set(data["ids"])) != len(data["ids"]) or data["embeddings"].shape != (len(data["ids"]), expected["embedding_dimension"]):
        raise ValueError("Invalid cached embedding shape/IDs")
    if not torch.isfinite(data["embeddings"]).all():
        raise ValueError("Nonfinite cached embeddings")
    return data["ids"], data["embeddings"]
