import json
import torch
from torch.nn import functional as F
from ..data.cc3m import load_rgb
from ..utils.config import checked_path, file_fingerprint, fingerprint
from ..utils.cache import load_cache, save_cache
from .metrics import evaluate_metrics


def rank_queries(features, gallery_features, gallery_ids, queries, k=50):
    """Bound memory by caller's query chunk. Rank CIRR subset independently."""
    scores = F.normalize(features, dim=-1) @ F.normalize(gallery_features, dim=-1).T
    lookup = {key: i for i, key in enumerate(gallery_ids)}
    rankings, subsets = [], []
    for row, query in zip(scores, queries):
        reference = lookup[query["reference"]]
        row[reference] = -torch.inf
        indices = row.argsort(descending=True, stable=True)[:min(k, len(gallery_ids) - 1)].tolist()
        rankings.append([gallery_ids[i] for i in indices])
        if "subset" in query:
            members = [key for key in query["subset"] if key != query["reference"]]
            if len(set(members)) != len(members) or not members:
                raise ValueError("Invalid CIRR subset")
            order = row[[lookup[key] for key in members]].argsort(descending=True, stable=True).tolist()
            subsets.append([members[i] for i in order])
    return rankings, subsets


@torch.no_grad()
def evaluate(model, gallery, queries, config, benchmark, split, trained_checkpoint,
             gallery_manifest, cache_path=None):
    model.eval()
    allow, device = config["runtime"]["allow_server_paths"], next(model.parameters()).device
    provenance = model.backbone.provenance
    metadata = {"benchmark": benchmark, "backbone_type": provenance["source"],
                "base_checkpoint_fingerprint": provenance["base_sha256"],
                "trained_checkpoint_fingerprint": file_fingerprint(trained_checkpoint, allow),
                "embedding_dimension": model.backbone.embedding_dim, "config_fingerprint": fingerprint(config),
                "gallery_fingerprint": file_fingerprint(gallery_manifest, allow), "split": split}
    image_map = {r["id"]: r["local_path"] for r in gallery}
    expected_ids = list(image_map)
    for q in queries:
        required = [q["reference"]] + q["targets"] + q.get("subset", [])
        if any(key not in image_map for key in required):
            raise ValueError("Query references IDs outside the supplied gallery")
    cache = checked_path(cache_path, allow) if cache_path else None
    if cache is not None and cache.exists():
        ids, gallery_features = load_cache(cache, metadata, allow)
        if ids != expected_ids:
            raise ValueError("Cache gallery ID/order mismatch")
    else:
        ids, features = expected_ids, []
        bs = config["evaluation"]["batch_size"]
        for start in range(0, len(gallery), bs):
            images = torch.stack([model.backbone.preprocess(load_rgb(r["local_path"], allow)) for r in gallery[start:start + bs]])
            features.append(model.backbone.encode_image(images.to(device)).cpu())
        gallery_features = torch.cat(features)
        if cache is not None:
            save_cache(cache, ids, gallery_features, metadata, allow)
    rankings, subsets = [], []
    chunk = config["evaluation"]["query_chunk_size"]
    for start in range(0, len(queries), chunk):
        current = queries[start:start + chunk]
        images = torch.stack([model.backbone.preprocess(load_rgb(image_map[q["reference"]], allow)) for q in current])
        features = model.forward_inference(images.to(device), [q["text"] for q in current]).cpu()
        r, s = rank_queries(features, gallery_features, ids, current)
        rankings.extend(r)
        subsets.extend(s)
    if split == "val":
        return {"metrics": evaluate_metrics(benchmark, rankings, [q["targets"] for q in queries], subsets or None)}
    if benchmark == "cirr":
        return {"recall_submission": {"version": "rc2", "metric": "recall", **{q["id"]: r for q, r in zip(queries, rankings)}},
                "subset_submission": {"version": "rc2", "metric": "recall_subset", **{q["id"]: r[:3] for q, r in zip(queries, subsets)}}}
    return {"submission": {q["id"]: r for q, r in zip(queries, rankings)}}
