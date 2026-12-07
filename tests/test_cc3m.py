import json
import unittest
from pathlib import Path
from helpers import PIL, tempdir


@unittest.skipUnless(PIL, "Pillow unavailable")
class CC3MTests(unittest.TestCase):
    def test_manifest_and_rgb(self):
        from PIL import Image
        from diffmacco2.data.cc3m import CC3MDataset
        with tempdir() as d:
            path = Path(d)
            image = path / "not-an-images-subdirectory.png"
            Image.new("L", (3, 5), 128).save(image)
            manifest = path / "manifest.jsonl"
            manifest.write_text(json.dumps({"sample_index": 41, "caption": "a bird", "local_path": str(image)}) + "\n", encoding="utf-8")
            dataset = CC3MDataset(manifest, lambda x: x, tokenizer=lambda texts: [[1, 2]])
            self.assertEqual(len(dataset), 1)
            self.assertEqual(dataset[0]["image"].mode, "RGB")
            self.assertEqual(dataset[0]["image"].size, (3, 5))
            self.assertEqual(dataset[0]["tokens"], [1, 2])

    def test_missing_and_corrupt(self):
        from diffmacco2.data.cc3m import load_rgb, CorruptImageError
        with tempdir() as d:
            with self.assertRaises(FileNotFoundError):
                load_rgb(Path(d) / "missing.png")
            path = Path(d) / "bad.png"
            path.write_bytes(b"not an image")
            with self.assertRaises(CorruptImageError):
                load_rgb(path)
