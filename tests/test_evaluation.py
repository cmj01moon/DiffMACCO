import json
import unittest
from pathlib import Path
from helpers import TORCH, tempdir
from diffmacco2.evaluation.metrics import recall, average_precision, evaluate_metrics, fashioniq_average
from diffmacco2.evaluation.datasets import read_queries


class EvaluationTests(unittest.TestCase):
    def test_metric_oracles(self):
        self.assertEqual(recall([["a", "b"], ["a", "b"]], [["a"], ["b"]], 1), 50)
        self.assertAlmostEqual(average_precision(["a", "x", "b"], ["a", "b"], 5), (1 + 2 / 3) / 2)
        self.assertEqual(evaluate_metrics("circo", [["a", "b"]], [["a", "b"]])["mAP@5"], 100)
        self.assertEqual(fashioniq_average({k: {"R@10": 30, "R@50": 60} for k in ("dress", "shirt", "toptee")}), {"R@10": 30, "R@50": 60})
        with self.assertRaises(ValueError):
            fashioniq_average({})

    def test_official_annotation_adapters(self):
        with tempdir() as d:
            path = Path(d) / "annotations.json"
            fixtures = [("fashioniq", [{"candidate": "ref", "target": "target", "captions": ["red", "short"]}], "dress"),
                        ("cirr", [{"pairid": 1, "reference": "ref", "target_hard": "target", "caption": "red", "img_set": {"members": ["ref", "target"]}}], None),
                        ("circo", [{"id": 1, "reference_img_id": "ref", "target_img_id": "target", "gt_img_ids": ["target"], "relative_caption": "red"}], None)]
            for name, records, category in fixtures:
                path.write_text(json.dumps(records), encoding="utf-8")
                queries = read_queries(path, name, "val", category)
                self.assertEqual(queries[0]["targets"], ["target"])

    @unittest.skipUnless(TORCH, "PyTorch unavailable")
    def test_reference_exclusion_and_independent_subset(self):
        import torch
        from diffmacco2.evaluation.retrieval import rank_queries
        query = {"reference": "ref", "subset": ["ref", "a", "b"]}
        rankings, subsets = rank_queries(torch.tensor([[1., 0.]]), torch.tensor([[1., 0.], [0., 1.], [-1., 0.]]),
                                         ["ref", "a", "b"], [query], k=1)
        self.assertEqual(rankings, [["a"]])
        self.assertEqual(subsets, [["a", "b"]])
