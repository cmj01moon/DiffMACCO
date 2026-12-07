"""CoreNLP constituency output -> stable NP/VP/PP spans. No parser installation."""
import json
import hashlib
import re
from urllib.request import Request, urlopen
from ..utils.config import checked_path, file_fingerprint, fingerprint


def extract_phrases(parse):
    tokens = re.findall(r"\(|\)|[^\s()]+", parse)
    cursor, leaves, spans = 0, [], []

    def node():
        nonlocal cursor
        if cursor >= len(tokens) or tokens[cursor] != "(":
            raise ValueError("Malformed constituency tree")
        cursor += 1
        label = tokens[cursor]
        cursor += 1
        start = len(leaves)
        while cursor < len(tokens) and tokens[cursor] != ")":
            if tokens[cursor] == "(":
                node()
            else:
                leaves.append(tokens[cursor])
                cursor += 1
        if cursor >= len(tokens):
            raise ValueError("Unclosed constituency tree")
        cursor += 1
        if label in {"NP", "VP", "PP"}:
            spans.append((start, len(leaves), label))

    node()
    if cursor != len(tokens):
        raise ValueError("Trailing parse tokens")
    result, seen = [], set()
    # IMPLEMENTATION_CHOICE: retain nested spans, deduplicate exact text in order.
    replacements = {"-LRB-": "(", "-RRB-": ")", "-LSB-": "[", "-RSB-": "]"}
    for start, end, label in sorted(spans, key=lambda x: (x[0], -x[1], x[2])):
        text = " ".join(replacements.get(t, t) for t in leaves[start:end])
        if text and text not in seen:
            result.append({"text": text, "label": label, "start": start, "end": end})
            seen.add(text)
    return result


def parse_caption(caption, endpoint, timeout=60):
    props = json.dumps({"annotators": "tokenize,ssplit,pos,parse", "outputFormat": "json"})
    from urllib.parse import urlencode
    request = Request(endpoint.rstrip("/") + "/?" + urlencode({"properties": props}),
                      data=caption.encode("utf-8"), headers={"Content-Type": "text/plain; charset=utf-8"})
    with urlopen(request, timeout=timeout) as response:
        result = json.load(response)
    phrases, seen = [], set()
    for sentence_no, sentence in enumerate(result["sentences"]):
        for phrase in extract_phrases(sentence["parse"]):
            if phrase["text"] not in seen:
                phrases.append(dict(phrase, sentence=sentence_no))
                seen.add(phrase["text"])
    return phrases


class PhraseCache:
    def __init__(self, path, manifest, allow_server_paths=False):
        raw = checked_path(path, allow_server_paths).read_bytes()
        self.payload = json.loads(raw)
        if self.payload["schema"] != 1 or self.payload["manifest_sha256"] != file_fingerprint(manifest, allow_server_paths):
            raise ValueError("Phrase cache manifest/schema mismatch")
        if self.payload.get("complete") is False:
            raise ValueError("Cannot train with incomplete phrase cache")
        parser = self.payload.get("parser")
        if not isinstance(parser, dict) or not all(parser.get(k) for k in ("version", "model")):
            raise ValueError("Phrase cache must identify parser version and model")
        # Hash the same bytes that were parsed, not a second potentially changed read.
        self.provenance = {"sha256": hashlib.sha256(raw).hexdigest(), "parser": parser,
                           "manifest_sha256": self.payload["manifest_sha256"], "schema": self.payload["schema"]}

    def get(self, record):
        entry = self.payload["samples"][str(record["sample_index"])]
        if entry["caption_sha256"] != fingerprint(record["caption"]):
            raise ValueError("Phrase cache caption mismatch")
        phrases = [p["text"] for p in entry["phrases"]]
        if not phrases:
            # IMPLEMENTATION_CHOICE: fail early; never substitute full caption.
            raise ValueError(f"Zero phrases for sample {record['sample_index']}")
        return phrases


def encode_phrase_batch(phrases, tokenizer, encode_text, device):
    import torch
    if not phrases or any(not p for p in phrases):
        raise ValueError("Each sample must have at least one extracted phrase")
    flat = [text for sample in phrases for text in sample]
    features = encode_text(tokenizer(flat).to(device))
    lengths = [len(x) for x in phrases]
    chunks = features.split(lengths)
    padded = torch.nn.utils.rnn.pad_sequence(chunks, batch_first=True)
    valid = torch.arange(max(lengths), device=device)[None, :] < torch.tensor(lengths, device=device)[:, None]
    return padded, valid
