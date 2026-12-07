"""Explicit official-annotation adapters and an ID->local_path gallery manifest.

No image-root reconstruction: the caller supplies all gallery paths in JSONL.
FashionIQ files must come from Original-Split. The split is a required CLI choice.
"""
import json
from ..utils.config import checked_path


def read_gallery(path, allow_server_paths=False):
    rows = [json.loads(line) for line in checked_path(path, allow_server_paths).read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [str(row["id"]) for row in rows]
    if not rows or len(set(ids)) != len(ids):
        raise ValueError("Gallery must be nonempty with unique id/local_path records")
    return [{"id": str(row["id"]), "local_path": row["local_path"]} for row in rows]


def read_queries(path, benchmark, split, category=None, allow_server_paths=False):
    raw = json.loads(checked_path(path, allow_server_paths).read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError("Expected nonempty official annotation list")
    queries = []
    for i, row in enumerate(raw):
        if benchmark == "fashioniq":
            if category not in ("dress", "shirt", "toptee"):
                raise ValueError("FashionIQ requires dress/shirt/toptee")
            if len(row["captions"]) != 2:
                raise ValueError("FashionIQ requires two relative captions")
            # IMPLEMENTATION_CHOICE: fixed annotation order joined by '. '.
            q = {"id": str(i), "reference": str(row["candidate"]),
                 "text": ". ".join(c.strip().rstrip(".") for c in row["captions"]),
                 "targets": [str(row["target"])] if "target" in row else [], "category": category}
        elif benchmark == "cirr":
            q = {"id": str(row["pairid"]), "reference": str(row["reference"]),
                 "text": row["caption"], "targets": [str(row["target_hard"])] if "target_hard" in row else [],
                 "subset": [str(x) for x in row["img_set"]["members"]]}
        elif benchmark == "circo":
            targets = {str(x) for x in row.get("gt_img_ids", [])}
            if split == "val" and str(row["target_img_id"]) not in targets:
                raise ValueError("CIRCO target_img_id must occur in official gt_img_ids")
            q = {"id": str(row["id"]), "reference": str(row["reference_img_id"]),
                 "text": row["relative_caption"], "targets": sorted(targets)}
        else:
            raise ValueError("Unknown benchmark")
        if split == "val" and not q["targets"]:
            raise ValueError("Validation requires ground truth")
        if q["reference"] in q["targets"]:
            raise ValueError("Reference cannot be a retrieval target")
        queries.append(q)
    if len({q["id"] for q in queries}) != len(queries):
        raise ValueError("Duplicate query ID")
    return queries
