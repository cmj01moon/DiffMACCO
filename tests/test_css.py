import ast
import unittest
from helpers import ROOT, TORCH


class CSSSpatialTests(unittest.TestCase):
    def test_groups_without_torch(self):
        # Execute the actual pure function AST, not a duplicate implementation.
        module = ast.parse((ROOT / "src/diffmacco2/models/css.py").read_text())
        definition = next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == "spatial_groups")
        scope = {}
        exec(compile(ast.Module(body=[definition], type_ignores=[]), "css.py", "exec"), scope)
        groups = scope["spatial_groups"](16, 4)
        self.assertEqual(len(groups), 16)
        self.assertTrue(all(len(g) == 16 for g in groups))
        flat = [p for g in groups for p in g]
        self.assertEqual(sorted(flat), list(range(256)))
        self.assertEqual(len(set(flat)), 256)
        for group in groups:
            rows, cols = {p // 16 for p in group}, {p % 16 for p in group}
            self.assertEqual(max(rows) - min(rows), 3)
            self.assertEqual(max(cols) - min(cols), 3)

    @unittest.skipUnless(TORCH, "PyTorch unavailable")
    def test_independent_encoding(self):
        import torch
        from helpers import tiny_backbone
        from diffmacco2.models.css import css_features, spatial_groups
        b = tiny_backbone()
        x = torch.randn(2, 3, 8, 8)
        tokens = b.image_tokens(x)
        expected = torch.stack([b.encode_tokens(tokens[:, [0] + [i + 1 for i in group]])
                                for group in spatial_groups(4, 2)], dim=1)
        actual = css_features(b, x, 2, 3)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
