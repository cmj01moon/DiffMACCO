import argparse
import json
from diffmacco2.utils.config import checked_path, validate_config


def main(benchmark):
    p = argparse.ArgumentParser(description=benchmark + " evaluation against explicit official annotations")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--gallery-manifest", required=True)
    p.add_argument("--annotations", required=True)
    p.add_argument("--split", choices=("val", "test"), required=True)
    p.add_argument("--category", choices=("dress", "shirt", "toptee"))
    p.add_argument("--cache")
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--allow-server-paths", action="store_true")
    args = p.parse_args()
    if benchmark == "fashioniq" and args.split == "test":
        p.error("FashionIQ evaluator supports labeled Original-Split validation; test submission protocol must be verified separately")
    from diffmacco2.utils.checkpoint import read_checkpoint
    from diffmacco2.backbones.clip_l14 import build_backbone
    from diffmacco2.models.diffcomp import DiffComp
    from diffmacco2.evaluation.datasets import read_gallery, read_queries
    from diffmacco2.evaluation.retrieval import evaluate
    data = read_checkpoint(args.checkpoint, args.allow_server_paths)
    c = data["config"]
    c["runtime"]["device"] = args.device
    c["runtime"]["allow_server_paths"] = args.allow_server_paths
    validate_config(c)
    model = DiffComp(build_backbone(c), c)
    if model.backbone.provenance != data["backbone"]:
        raise ValueError("Trained/base checkpoint provenance mismatch")
    model.load_state_dict(data["model"], strict=True)
    model.to(args.device)
    gallery = read_gallery(args.gallery_manifest, args.allow_server_paths)
    queries = read_queries(args.annotations, benchmark, args.split, args.category, args.allow_server_paths)
    result = evaluate(model, gallery, queries, c, benchmark, args.split, args.checkpoint,
                      args.gallery_manifest, args.cache)
    if benchmark == "fashioniq":
        result["category"] = args.category
        result["protocol"] = "Original-Split"
    output = checked_path(args.output, args.allow_server_paths)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    # Submission payloads also emitted as standalone files accepted by servers.
    for name, value in result.items():
        if name.endswith("submission"):
            output.with_name(output.stem + "_" + name + ".json").write_text(json.dumps(value), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if not k.endswith("submission")}, indent=2))
