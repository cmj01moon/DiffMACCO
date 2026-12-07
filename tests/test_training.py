import json
import unittest
from pathlib import Path
from unittest.mock import patch
from helpers import TORCH, PIL, tempdir, config


@unittest.skipUnless(TORCH and PIL, "PyTorch and Pillow required")
class SyntheticTrainingTests(unittest.TestCase):
    def test_tiny_cpu_loop_checkpoint_resume_and_output_protection(self):
        import torch
        from PIL import Image
        from helpers import tiny_backbone
        from diffmacco2.training.trainer import train
        from diffmacco2.utils.checkpoint import read_checkpoint
        from diffmacco2.utils.config import file_fingerprint, fingerprint
        with tempdir() as d:
            root = Path(d)
            rows = []
            for i in range(2):
                image = root / f"{i}.png"
                Image.new("RGB", (8, 8), (30 + i * 100, 80, 100)).save(image)
                rows.append({"sample_index": i, "caption": f"bird {i}", "local_path": str(image)})
            manifest = root / "manifest.jsonl"
            manifest.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            phrase_path = root / "phrases.json"
            phrase_path.write_text(json.dumps({"schema": 1, "parser": {"version": "mock", "model": "mock"}, "manifest_sha256": file_fingerprint(manifest),
                                               "samples": {str(i): {"caption_sha256": fingerprint(r["caption"]),
                                                                    "phrases": [{"text": "bird", "label": "NP"}]}
                                                           for i, r in enumerate(rows)}}), encoding="utf-8")
            c = config()
            c["data"].update(manifest=str(manifest), phrases=str(phrase_path))
            c["training"].update(batch_size=2, epochs=1)
            c["runtime"]["output_dir"] = str(root / "run")

            def build(_):
                b = tiny_backbone()
                b.preprocess = lambda image: torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8).reshape(8, 8, 3).permute(2, 0, 1).float() / 255
                return b

            with patch("diffmacco2.training.trainer.build_backbone", side_effect=build):
                result = train(c)
                self.assertEqual(result, {"epochs": 1, "steps": 1})
                checkpoint = root / "run/last.pt"
                state = read_checkpoint(checkpoint)
                self.assertEqual(state["dataset_count"], 2)
                self.assertEqual(train(c, resume=checkpoint), result)
                with self.assertRaises(FileExistsError):
                    train(c)
