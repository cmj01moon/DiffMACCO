import _bootstrap
import argparse
import json
from diffmacco2.utils.config import load_config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--base-checkpoint")
    p.add_argument("--allow-server-paths", action="store_true")
    args = p.parse_args()
    c = load_config(args.config)
    c["runtime"]["allow_server_paths"] = args.allow_server_paths
    if args.base_checkpoint:
        c["backbone"]["checkpoint"] = args.base_checkpoint
    from diffmacco2.backbones.clip_l14 import build_backbone, architecture
    from diffmacco2.models.diffcomp import DiffComp
    from diffmacco2.utils.diagnostics import parameter_report
    model = DiffComp(build_backbone(c), c)
    print(json.dumps({"architecture": architecture(model.backbone.clip), "parameters": parameter_report(model),
                      "provenance": model.backbone.provenance}, indent=2))


if __name__ == "__main__":
    main()
