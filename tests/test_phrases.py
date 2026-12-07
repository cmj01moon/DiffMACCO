import json
import unittest
from pathlib import Path
from helpers import tempdir, TORCH
from diffmacco2.data.phrases import extract_phrases, PhraseCache
from diffmacco2.utils.config import file_fingerprint, fingerprint


class PhraseTests(unittest.TestCase):
    def test_np_vp_pp(self):
        parsed = "(ROOT (S (NP (DT a) (NN girl)) (VP (VBG reading) (NP (DT a) (NN book)) (PP (IN at) (NP (DT a) (NN table))))))"
        phrases = extract_phrases(parsed)
        self.assertEqual({p["label"] for p in phrases}, {"NP", "VP", "PP"})
        self.assertIn("a girl", [p["text"] for p in phrases])
        self.assertIn("at a table", [p["text"] for p in phrases])

    def test_dedup_and_invalid(self):
        self.assertEqual(len(extract_phrases("(ROOT (NP (NP (NN cat))))")), 1)
        self.assertEqual(extract_phrases("(ROOT (UH hello))"), [])
        with self.assertRaises(ValueError):
            extract_phrases("(ROOT (NP (NN cat))")

    def test_serialization_and_caption_mapping(self):
        with tempdir() as d:
            path = Path(d)
            manifest = path / "manifest.jsonl"
            manifest.write_text("synthetic", encoding="utf-8")
            payload = {"schema": 1, "parser": {"version": "mock", "model": "mock"}, "manifest_sha256": file_fingerprint(manifest), "samples": {
                "7": {"caption_sha256": fingerprint("a cat"), "phrases": [{"text": "a cat", "label": "NP"}]}}}
            cache_path = path / "phrases.json"
            cache_path.write_text(json.dumps(payload), encoding="utf-8")
            cache = PhraseCache(cache_path, manifest)
            self.assertEqual(cache.get({"sample_index": 7, "caption": "a cat"}), ["a cat"])
            with self.assertRaises(ValueError):
                cache.get({"sample_index": 7, "caption": "a dog"})
            cache.payload["samples"]["7"]["phrases"] = []
            with self.assertRaises(ValueError):
                cache.get({"sample_index": 7, "caption": "a cat"})

    @unittest.skipUnless(TORCH, "PyTorch unavailable")
    def test_variable_batch(self):
        from helpers import tiny_backbone
        from diffmacco2.data.phrases import encode_phrase_batch
        b = tiny_backbone()
        x, valid = encode_phrase_batch([["a"], ["b", "c"]], b.tokenizer, b.encode_text, "cpu")
        self.assertEqual(tuple(x.shape), (2, 2, 8))
        self.assertEqual(valid.tolist(), [[True, False], [True, True]])
