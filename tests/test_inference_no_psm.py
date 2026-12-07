import unittest
from unittest.mock import patch
from helpers import TORCH


@unittest.skipUnless(TORCH, "PyTorch unavailable")
class InferenceTests(unittest.TestCase):
    def test_no_psm_or_masked_encoder(self):
        import torch
        from helpers import tiny_model
        model = tiny_model().eval()
        with patch.object(model.psm, "forward", side_effect=AssertionError("PSM called")), patch(
                "diffmacco2.models.diffcomp.masked_visual_features", side_effect=AssertionError("masked encoder called")):
            result = model.forward_inference(torch.randn(2, 3, 8, 8), ["red", "blue"])
        self.assertEqual(tuple(result.shape), (2, 8))

    def test_train_backward(self):
        import torch
        from helpers import tiny_model
        model = tiny_model()
        losses = model.forward_train(torch.randn(2, 3, 8, 8), ["a cat", "a dog"], [["cat"], ["dog", "a dog"]], 1)
        losses["L_total"].backward()
        self.assertIsNotNone(model.psm.scale.grad)
        self.assertTrue(torch.isfinite(model.psm.scale.grad))
