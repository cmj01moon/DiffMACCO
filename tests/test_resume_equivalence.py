import copy
import json
import unittest
from pathlib import Path
from unittest.mock import patch
from helpers import TORCH, PIL, tempdir, config, EVIDENCE


class SimulatedInterruption(RuntimeError):
    pass


@unittest.skipUnless(TORCH and PIL, "PyTorch and Pillow required")
class ResumeEquivalenceTests(unittest.TestCase):
    def fixture(self, directory):
        from PIL import Image
        from diffmacco2.utils.config import file_fingerprint, fingerprint
        root = Path(directory)
        rows = []
        for i in range(6):
            image = root / f"image-{i}.png"
            Image.new("RGB", (8, 8), (20 + i * 30, 40 + i * 10, 140 - i * 15)).save(image)
            rows.append({"sample_index": i, "caption": f"bird color {i}", "local_path": str(image)})
        manifest, phrases = root / "manifest.jsonl", root / "phrases.json"
        manifest.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
        phrases.write_text(json.dumps({"schema": 1, "parser": {"version": "synthetic-v1", "model": "synthetic-model"},
                                      "manifest_sha256": file_fingerprint(manifest),
                                      "samples": {str(i): {"caption_sha256": fingerprint(row["caption"]),
                                                           "phrases": [{"text": f"bird {i}", "label": "NP"}]}
                                                  for i, row in enumerate(rows)}}), encoding="utf-8")
        c = config()
        c["data"].update(manifest=str(manifest), phrases=str(phrases))
        c["training"].update(epochs=3, batch_size=2)
        c["runtime"]["output_dir"] = str(root / "interrupted")
        return c, phrases

    @staticmethod
    def build(c):
        import torch
        from helpers import tiny_backbone
        from diffmacco2.backbones.clip_l14 import configure_finetuning
        b = tiny_backbone()
        configure_finetuning(b.clip, dict(c["finetune"], visual_blocks=1, text_blocks=2))
        b.preprocess = lambda image: torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8).reshape(8, 8, 3).permute(2, 0, 1).float() / 255
        return b

    def interrupted_run(self, c):
        from diffmacco2.training.trainer import train
        from diffmacco2.utils.checkpoint import save_checkpoint
        def save_then_interrupt(*args, **kwargs):
            save_checkpoint(*args, **kwargs)
            raise SimulatedInterruption("Stop after completed epoch checkpoint")
        with patch("diffmacco2.training.trainer.build_backbone", side_effect=self.build), patch(
                "diffmacco2.training.trainer.save_checkpoint", side_effect=save_then_interrupt):
            with self.assertRaises(SimulatedInterruption):
                train(c)
        return Path(c["runtime"]["output_dir"]) / "last.pt"

    def assert_nested_equal(self, a, b):
        import torch
        if isinstance(a, torch.Tensor):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        elif isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys())
            for key in a:
                self.assert_nested_equal(a[key], b[key])
        elif isinstance(a, (list, tuple)):
            self.assertEqual(len(a), len(b))
            for left, right in zip(a, b):
                self.assert_nested_equal(left, right)
        else:
            self.assertEqual(a, b)

    def test_three_epoch_continuous_equals_interrupted_resume(self):
        import torch
        from diffmacco2.training.trainer import train
        from diffmacco2.utils.checkpoint import read_checkpoint
        with tempdir() as directory:
            c, _ = self.fixture(directory)
            full = copy.deepcopy(c)
            full["runtime"]["output_dir"] = str(Path(directory) / "continuous")
            from diffmacco2.models.diffcomp import DiffComp
            original_forward = DiffComp.forward_train
            seen = []
            def trace(model, images, captions, phrases, tau):
                seen.append((tuple(captions), tau))
                return original_forward(model, images, captions, phrases, tau)
            with patch.object(DiffComp, "forward_train", trace):
                with patch("diffmacco2.training.trainer.build_backbone", side_effect=self.build):
                    train(full)
                continuous_order = list(seen)
                seen.clear()
                checkpoint = self.interrupted_run(c)
                before = read_checkpoint(checkpoint)
                self.assertEqual(before["epoch"], 0)
                self.assertEqual(before["global_step"], 3)
                with patch("diffmacco2.training.trainer.build_backbone", side_effect=self.build):
                    result = train(c, resume=checkpoint)
                self.assertEqual(seen, continuous_order)
            uninterrupted = read_checkpoint(Path(full["runtime"]["output_dir"]) / "last.pt")
            resumed = read_checkpoint(checkpoint)
            self.assertEqual(result, {"epochs": 3, "steps": 9})
            for field in ("model", "optimizer", "torch_rng", "python_rng", "loader_rng", "epoch", "global_step", "phrase_cache"):
                self.assert_nested_equal(uninterrupted[field], resumed[field])
            logs = [json.loads(line) for line in (checkpoint.parent / "metrics.jsonl").read_text().splitlines()]
            full_logs = [json.loads(line) for line in (Path(full["runtime"]["output_dir"]) / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual(logs, full_logs)
            changed = [name for name in resumed["model"] if not torch.equal(before["model"][name], resumed["model"][name])]
            self.assertTrue(changed)
            self.assertFalse(any(name.startswith("backbone.clip.visual.transformer.resblocks.0.") for name in changed))
            EVIDENCE["resume_equivalence"] = {"epochs": 3, "steps": 9, "resumed_steps": 6,
                                              "max_parameter_difference": 0.0, "optimizer_exact_match": True,
                                              "sample_order_and_tau_match": True, "loss_trace_exact_match": True,
                                              "changed_parameters_after_resume": len(changed)}

    def test_same_path_phrase_or_parser_mutation_rejects_before_resume(self):
        from diffmacco2.training.trainer import train
        with tempdir() as directory:
            c, phrases = self.fixture(directory)
            checkpoint = self.interrupted_run(c)
            original = phrases.read_bytes()
            before_checkpoint = checkpoint.read_bytes()
            before_log = (checkpoint.parent / "metrics.jsonl").read_bytes()
            for mutation in ("phrases", "parser"):
                payload = json.loads(original)
                if mutation == "phrases":
                    payload["samples"]["0"]["phrases"][0]["text"] = "different phrase"
                else:
                    payload["parser"]["model"] = "different-parser-model"
                phrases.write_text(json.dumps(payload), encoding="utf-8")
                with patch("diffmacco2.training.trainer.build_backbone", side_effect=self.build):
                    with self.assertRaisesRegex(ValueError, "phrase cache"):
                        train(c, resume=checkpoint)
                self.assertEqual(checkpoint.read_bytes(), before_checkpoint)
                self.assertEqual((checkpoint.parent / "metrics.jsonl").read_bytes(), before_log)
            phrases.write_bytes(original)
            EVIDENCE["phrase_resume_guard"] = {"same_path_content_change_rejected": True,
                                               "parser_change_rejected": True, "checkpoint_and_logs_unchanged": True}

    def test_legacy_checkpoint_without_phrase_identity_is_rejected(self):
        import torch
        from diffmacco2.training.trainer import train
        from diffmacco2.utils.checkpoint import read_checkpoint
        with tempdir() as directory:
            c, _ = self.fixture(directory)
            checkpoint = self.interrupted_run(c)
            payload = read_checkpoint(checkpoint)
            payload["schema"] = 1
            payload.pop("phrase_cache")
            legacy = checkpoint.parent / "legacy.pt"
            torch.save(payload, legacy)
            with patch("diffmacco2.training.trainer.build_backbone", side_effect=self.build):
                with self.assertRaisesRegex(ValueError, "Legacy checkpoint"):
                    train(c, resume=legacy)
