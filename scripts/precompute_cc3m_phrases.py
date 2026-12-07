import _bootstrap
import argparse
import json
from diffmacco2.data.phrases import parse_caption
from diffmacco2.data.precompute import precompute_phrases


def main():
    p = argparse.ArgumentParser(description="Explicit CoreNLP preprocessing; does not load images")
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--endpoint", required=True)
    p.add_argument("--parser-version", required=True, help="Record installed version; paper version is UNRESOLVED")
    p.add_argument("--parser-model", required=True)
    p.add_argument("--allow-server-paths", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--checkpoint-every", type=int, default=100)
    p.add_argument("--max-attempts", type=int, default=3)
    p.add_argument("--retry-delay", type=float, default=1.0)
    p.add_argument("--timeout", type=float, default=60.0)
    args = p.parse_args()
    if args.timeout <= 0:
        p.error("--timeout must be positive")
    summary = precompute_phrases(
        args.manifest, args.output, lambda caption: parse_caption(caption, args.endpoint, args.timeout),
        {"version": args.parser_version, "model": args.parser_model, "endpoint": args.endpoint},
        resume=args.resume, checkpoint_every=args.checkpoint_every, max_attempts=args.max_attempts,
        retry_delay=args.retry_delay, allow_server_paths=args.allow_server_paths,
        progress=lambda record: print(json.dumps(record, ensure_ascii=False), flush=True))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
