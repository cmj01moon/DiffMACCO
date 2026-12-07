import json
from contextlib import closing
import sqlite3
import unittest
from pathlib import Path
from helpers import PIL, tempdir, EVIDENCE


@unittest.skipUnless(PIL, "Pillow unavailable")
class PrecomputeTests(unittest.TestCase):
    def fixture(self, directory):
        root = Path(directory)
        manifest = root / "manifest.jsonl"
        manifest.write_text("\n".join(json.dumps({"sample_index": i, "caption": f"caption {i}", "local_path": "unused.png"}) for i in range(4)), encoding="utf-8")
        return manifest, root / "phrases.json", {"version": "fake-1", "model": "fake-model"}

    @staticmethod
    def parse(caption):
        return [{"text": caption, "label": "NP", "start": 0, "end": 2}]

    def test_timeout_retry_persists_failure_and_resumes_only_failed(self):
        from diffmacco2.data.precompute import precompute_phrases, IncompletePreprocessing
        from diffmacco2.data.phrases import PhraseCache
        with tempdir() as directory:
            manifest, output, metadata = self.fixture(directory)
            calls, delays = [], []
            def failing(caption):
                calls.append(caption)
                if caption == "caption 1":
                    raise TimeoutError("synthetic timeout")
                return self.parse(caption)
            with self.assertRaises(IncompletePreprocessing):
                precompute_phrases(manifest, output, failing, metadata, max_attempts=3,
                                   checkpoint_every=1, sleep=delays.append)
            self.assertFalse(output.exists())
            self.assertEqual(calls.count("caption 1"), 3)
            self.assertEqual(delays, [1.0, 2.0])
            with closing(sqlite3.connect(str(output) + ".progress.sqlite3")) as db:
                self.assertEqual(db.execute("SELECT status,attempts FROM samples WHERE sample_index='1'").fetchone(), ("failed", 3))
            resumed = []
            def healthy(caption):
                resumed.append(caption)
                return self.parse(caption)
            summary = precompute_phrases(manifest, output, healthy, metadata, resume=True)
            self.assertEqual(resumed, ["caption 1"])
            self.assertEqual(summary["completed"], 4)
            cache = PhraseCache(output, manifest)
            self.assertEqual(len(cache.payload["samples"]), 4)
            self.assertEqual(cache.get({"sample_index": 1, "caption": "caption 1"}), ["caption 1"])
            EVIDENCE["precompute_recovery"] = {"failed_attempts": 3, "retained_samples": 3,
                                              "reparsed_on_resume": resumed, "final_samples": 4}

    def test_interrupt_flushes_and_manifest_parser_mismatch_rejected(self):
        from diffmacco2.data.precompute import precompute_phrases
        with tempdir() as directory:
            manifest, output, metadata = self.fixture(directory)
            def interrupted(caption):
                if caption == "caption 2":
                    raise KeyboardInterrupt()
                return self.parse(caption)
            with self.assertRaises(KeyboardInterrupt):
                precompute_phrases(manifest, output, interrupted, metadata, checkpoint_every=100)
            with self.assertRaises(ValueError):
                precompute_phrases(manifest, output, self.parse, dict(metadata, model="other"), resume=True)
            original = manifest.read_bytes()
            manifest.write_bytes(original + b"\n")
            with self.assertRaises(ValueError):
                precompute_phrases(manifest, output, self.parse, metadata, resume=True)
            manifest.write_bytes(original)
            calls = []
            precompute_phrases(manifest, output, lambda c: (calls.append(c) or self.parse(c)), metadata, resume=True)
            self.assertEqual(calls, ["caption 2", "caption 3"])

    def test_zero_phrase_no_silent_drop_and_no_final_overwrite(self):
        from diffmacco2.data.precompute import precompute_phrases, IncompletePreprocessing
        with tempdir() as directory:
            manifest, output, metadata = self.fixture(directory)
            with self.assertRaises(IncompletePreprocessing):
                precompute_phrases(manifest, output, lambda c: [], metadata)
            self.assertFalse(output.exists())
            precompute_phrases(manifest, output, self.parse, metadata, resume=True)
            before = output.read_bytes()
            with self.assertRaises(FileExistsError):
                precompute_phrases(manifest, output, self.parse, metadata, resume=True)
            self.assertEqual(output.read_bytes(), before)
