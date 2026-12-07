import json
from pathlib import Path
from PIL import Image, UnidentifiedImageError
from ..utils.config import checked_path


class CorruptImageError(RuntimeError):
    pass


def read_manifest(path, allow_server_paths=False):
    records, seen = [], set()
    with checked_path(path, allow_server_paths).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                for key in ("sample_index", "caption", "local_path"):
                    if key not in row:
                        raise ValueError("Missing " + key)
                key = str(row["sample_index"])
                if key in seen:
                    raise ValueError("Duplicate sample_index " + key)
                if not isinstance(row["caption"], str) or not row["caption"].strip():
                    raise ValueError("Empty/non-string caption")
                if not isinstance(row["local_path"], str) or not row["local_path"]:
                    raise ValueError("Empty/non-string local_path")
                seen.add(key)
                records.append(row)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid manifest line {line_no}: {exc}") from exc
    if not records:
        raise ValueError("Empty manifest")
    return records


def load_rgb(path, allow_server_paths=False):
    path = checked_path(path, allow_server_paths)
    try:
        with Image.open(path) as im:
            return im.convert("RGB")
    except FileNotFoundError:
        raise FileNotFoundError(f"Manifest image missing: {path}") from None
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise CorruptImageError(f"Cannot decode image {path}: {exc}") from exc


class CC3MDataset:
    def __init__(self, manifest, preprocess, tokenizer=None, phrase_cache=None,
                 allow_server_paths=False):
        self.records = read_manifest(manifest, allow_server_paths)
        self.preprocess, self.tokenizer = preprocess, tokenizer
        self.phrase_cache, self.allow_server_paths = phrase_cache, allow_server_paths

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        # local_path is used verbatim; no images/ suffix or inferred image root.
        image = self.preprocess(load_rgb(row["local_path"], self.allow_server_paths))
        out = {"image": image, "caption": row["caption"], "sample_index": str(row["sample_index"])}
        if self.tokenizer is not None:
            out["tokens"] = self.tokenizer([row["caption"]])[0]
        if self.phrase_cache is not None:
            out["phrases"] = self.phrase_cache.get(row)
        return out


def collate_cc3m(samples):
    import torch
    return {"images": torch.stack([s["image"] for s in samples]),
            "captions": [s["caption"] for s in samples],
            "sample_indices": [s["sample_index"] for s in samples],
            "phrases": [s["phrases"] for s in samples]}
