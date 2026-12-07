import copy
import unittest
from pathlib import Path
from helpers import TORCH, tempdir


@unittest.skipUnless(TORCH, "PyTorch unavailable")
class CheckpointTests(unittest.TestCase):
    def test_roundtrip_and_resume_mismatch(self):
        import torch
        from helpers import tiny_model
        from diffmacco2.utils.checkpoint import save_checkpoint, read_checkpoint, resume_checkpoint
        model = tiny_model()
        opt = torch.optim.AdamW(model.parameters())
        generator = torch.Generator().manual_seed(5)
        phrase = {"sha256": "cache-hash", "parser": {"version": "mock", "model": "mock"}, "manifest_sha256": "manifest-hash", "schema": 1}
        with tempdir() as d:
            path = Path(d) / "mock.pt"
            save_checkpoint(path, model, opt, model.config, 1, 8, 16, "manifest-hash", generator, phrase_provenance=phrase)
            data = read_checkpoint(path)
            for key in ("epoch", "global_step", "model", "optimizer", "scaler", "config", "backbone",
                        "dataset_manifest", "dataset_count", "seed", "css", "psm", "dac", "temperature", "finetune"):
                self.assertIn(key, data)
            self.assertEqual(resume_checkpoint(path, model, opt, model.config, 16, "manifest-hash", generator, phrase_provenance=phrase), (2, 8))
            bad = copy.deepcopy(model.config)
            bad["training"]["seed"] += 1
            with self.assertRaises(ValueError):
                resume_checkpoint(path, model, opt, bad, 16, "manifest-hash", generator, phrase_provenance=phrase)
            with self.assertRaises(ValueError):
                resume_checkpoint(path, model, opt, model.config, 17, "manifest-hash", generator, phrase_provenance=phrase)
