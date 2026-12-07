"""Evaluate one model on FashionIQ val (Original-Split, 3 categories) and CIRCO val.

Galleries are built from the official split files (FashionIQ) and the archive
listing (CIRCO COCO2017 unlabeled), never from a directory walk.

Model sources:
  --checkpoint last.pt   trained DiffComp (full state restored)
  --config file.yaml     zero-shot baseline: untrained backbone + DAC (PSM unused at inference)
"""
import _bootstrap  # noqa: F401
import argparse
import csv
import json
import time
from pathlib import Path


def fashioniq_gallery(root, splits, category):
    names = json.loads((Path(splits) / f"split.{category}.val.json").read_text())
    return [{"id": str(n), "local_path": str(Path(root) / "images" / f"{n}.png")} for n in names]


def circo_gallery(root, listing):
    rows = []
    for line in Path(listing).read_text().splitlines():
        name = line.strip()
        if name.endswith(".jpg"):
            rows.append({"id": str(int(Path(name).stem)), "local_path": str(Path(root) / name)})
    return rows


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def build_model(args):
    import torch
    from diffmacco2.backbones.clip_l14 import build_backbone
    from diffmacco2.models.diffcomp import DiffComp
    from diffmacco2.utils.config import load_config, validate_config
    if args.checkpoint:
        from diffmacco2.utils.checkpoint import read_checkpoint
        if args.legacy_checkpoint:
            # Checkpoints written by an earlier revision of
            # this code, whose config fingerprint serialisation differs; load the state
            # without that check and record both hashes.
            from diffmacco2.utils.config import fingerprint
            data = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            print(json.dumps({"legacy_checkpoint": args.checkpoint, "stored_config_sha256": data.get("config_sha256"),
                              "recomputed_config_sha256": fingerprint(data["config"]),
                              "global_step": data.get("global_step"), "dataset_count": data.get("dataset_count")}), flush=True)
        else:
            data = read_checkpoint(args.checkpoint, True)
        c = data["config"]
        if args.base_checkpoint:
            c["backbone"]["checkpoint"] = args.base_checkpoint
    else:
        data, c = None, load_config(args.config)
    c["runtime"]["device"], c["runtime"]["allow_server_paths"] = args.device, True
    c["evaluation"]["batch_size"] = args.batch_size
    c["evaluation"]["query_chunk_size"] = args.batch_size
    validate_config(c)
    model = DiffComp(build_backbone(c), c)
    if data is not None:
        # The saved state holds every backbone parameter (frozen ones too), so
        # the base file only needs to be the same initialization by content.
        saved, current = data["backbone"], model.backbone.provenance
        if (saved["source"], saved["base_sha256"]) != (current["source"], current["base_sha256"]):
            raise ValueError(f"Base checkpoint differs from training: {saved} vs {current}")
        model.load_state_dict(data["model"], strict=True)
        del data
    return model.to(args.device).eval(), c, torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint")
    src.add_argument("--config")
    p.add_argument("--legacy-checkpoint", action="store_true", help="skip config fingerprint check (checkpoints from an earlier code revision)")
    p.add_argument("--base-checkpoint", help="override base weights path (content must match training)")
    p.add_argument("--fashioniq-root", required=True, help="directory containing images/<asin>.png")
    p.add_argument("--fashioniq-annotations", required=True, help="directory with captions/ and image_splits/")
    p.add_argument("--circo-root", required=True, help="directory containing unlabeled2017/*.jpg")
    p.add_argument("--circo-listing", required=True, help="archive listing with unlabeled2017/<id>.jpg lines")
    p.add_argument("--circo-annotations", required=True, help="CIRCO annotations/val.json")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    from diffmacco2.evaluation.datasets import read_gallery, read_queries
    from diffmacco2.evaluation.retrieval import evaluate
    from diffmacco2.evaluation.metrics import fashioniq_average
    out = Path(args.output_dir)
    model, config, torch = build_model(args)
    weights = args.checkpoint or config["backbone"]["checkpoint"]
    ann = Path(args.fashioniq_annotations)
    jobs = [("fashioniq", cat, fashioniq_gallery(args.fashioniq_root, ann / "image_splits", cat),
             ann / "captions" / f"cap.{cat}.val.json") for cat in ("dress", "shirt", "toptee")]
    jobs.append(("circo", "all", circo_gallery(args.circo_root, args.circo_listing), Path(args.circo_annotations)))
    metrics, rows, started = {}, [], time.time()
    for benchmark, category, gallery_rows, annotations in jobs:
        manifest = out / "galleries" / f"{benchmark}_{category}.jsonl"
        write_jsonl(manifest, gallery_rows)
        gallery = read_gallery(manifest, True)
        queries = read_queries(annotations, benchmark, "val", category if benchmark == "fashioniq" else None, True)
        print(json.dumps({"evaluating": f"{benchmark}/{category}", "gallery": len(gallery), "queries": len(queries)}), flush=True)
        result = evaluate(model, gallery, queries, config, benchmark, "val", weights, manifest,
                          out / "cache" / f"{benchmark}_{category}.pt")
        metrics[f"{benchmark}/{category}"] = result["metrics"]
        print(json.dumps({f"{benchmark}/{category}": result["metrics"]}), flush=True)
    metrics["fashioniq/average"] = fashioniq_average({c: metrics[f"fashioniq/{c}"] for c in ("dress", "shirt", "toptee")})
    for key, values in metrics.items():
        benchmark, category = key.split("/")
        for metric, value in values.items():
            rows.append({"name": args.name, "benchmark": benchmark, "category": category, "metric": metric, "value": value})
    out.mkdir(parents=True, exist_ok=True)
    summary = {"name": args.name, "source": config["backbone"]["source"], "weights": str(weights),
               "zero_shot": args.checkpoint is None, "metrics": metrics, "seconds": time.time() - started}
    (out / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
