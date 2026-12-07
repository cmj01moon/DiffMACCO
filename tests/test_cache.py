import unittest
from pathlib import Path
from helpers import TORCH, tempdir


@unittest.skipUnless(TORCH, "PyTorch unavailable")
class CacheTests(unittest.TestCase):
    def test_provenance_rejects_every_mismatch(self):
        import torch
        from diffmacco2.utils.cache import save_cache, load_cache
        meta = {"benchmark": "cirr", "backbone_type": "clip", "base_checkpoint_fingerprint": "a",
                "trained_checkpoint_fingerprint": "b", "embedding_dimension": 2,
                "config_fingerprint": "c", "gallery_fingerprint": "d", "split": "val"}
        with tempdir() as d:
            path = Path(d) / "gallery.pt"
            save_cache(path, ["a", "b"], torch.eye(2), meta)
            ids, features = load_cache(path, meta)
            self.assertEqual(ids, ["a", "b"])
            torch.testing.assert_close(features, torch.eye(2))
            for key in meta:
                changed = dict(meta)
                changed[key] = 3 if key == "embedding_dimension" else "different"
                with self.assertRaises(ValueError):
                    load_cache(path, changed)
