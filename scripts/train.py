import _bootstrap
import argparse
import json
from diffmacco2.utils.config import load_config


def main():
    p = argparse.ArgumentParser(description="DiffComp training; no implicit downloads")
    p.add_argument("--config", required=True)
    p.add_argument("--manifest")
    p.add_argument("--phrases")
    p.add_argument("--base-checkpoint")
    p.add_argument("--output-dir")
    p.add_argument("--resume")
    p.add_argument("--seed", type=int)
    p.add_argument("--device")
    p.add_argument("--allow-server-paths", action="store_true")
    p.add_argument("--smoke-steps", type=int)
    args = p.parse_args()
    c = load_config(args.config)
    for group, key, value in (("data", "manifest", args.manifest), ("data", "phrases", args.phrases),
                               ("backbone", "checkpoint", args.base_checkpoint), ("runtime", "output_dir", args.output_dir),
                               ("training", "seed", args.seed), ("runtime", "device", args.device)):
        if value is not None:
            c[group][key] = value
    c["runtime"]["allow_server_paths"] = args.allow_server_paths
    if args.smoke_steps is not None and args.smoke_steps < 1:
        p.error("--smoke-steps must be positive")
    from diffmacco2.training.trainer import train
    print(json.dumps(train(c, args.resume, args.smoke_steps), indent=2))


if __name__ == "__main__":
    main()
