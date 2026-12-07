import _bootstrap
import argparse
import json
from pathlib import Path
from diffmacco2.evaluation.metrics import fashioniq_average


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results", nargs=3)
    args = p.parse_args()
    from diffmacco2.utils.config import checked_path
    records = [json.loads(checked_path(path).read_text(encoding="utf-8")) for path in args.results]
    if any(r["protocol"] != "Original-Split" for r in records):
        raise ValueError("FashionIQ split mismatch")
    print(json.dumps(fashioniq_average({r["category"]: r["metrics"] for r in records}), indent=2))


if __name__ == "__main__":
    main()
