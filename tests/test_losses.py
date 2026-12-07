import math
import unittest
from helpers import TORCH


@unittest.skipUnless(TORCH, "PyTorch unavailable")
class LossTests(unittest.TestCase):
    def test_alignment(self):
        import torch
        from diffmacco2.models.losses import alignment_loss
        expected = math.log(1 + math.exp(-1))
        self.assertAlmostEqual(alignment_loss(torch.eye(2), torch.eye(2), 1).item(), expected, places=6)

    def test_difference_ratio_total(self):
        import torch
        from diffmacco2.models.losses import all_losses, difference_loss, ratio_loss
        p = {"similarity": torch.tensor([[[0.8, 0.2], [0.1, 0.9]]]),
             "salience": torch.tensor([[0.9, 0.1]]), "mask": torch.tensor([[1., 0.]])}
        self.assertAlmostEqual(difference_loss(p["similarity"], p["salience"], p["mask"]).item(), -0.8, places=6)
        self.assertAlmostEqual(ratio_loss(p["mask"]).item(), 0.04, places=6)
        self.assertEqual(difference_loss(p["similarity"], p["salience"], p["mask"] * 0).item(), 0)
        loss = all_losses(torch.ones(1, 2), torch.ones(1, 2), p, 1)
        torch.testing.assert_close(loss["L_total"], loss["L_align"] + loss["L_diff"] + loss["L_ratio"])
