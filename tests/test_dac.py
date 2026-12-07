import unittest
from helpers import TORCH


@unittest.skipUnless(TORCH, "PyTorch unavailable")
class DACTests(unittest.TestCase):
    def test_slerp_edges_and_direction(self):
        import torch
        from diffmacco2.models.dac import slerp
        a = torch.tensor([[1., 0.]])
        for b in (a, torch.tensor([[0., 1.]])):
            for w in (0., 0.4, 1.):
                self.assertTrue(torch.isfinite(slerp(a, b, w)).all())
            torch.testing.assert_close(slerp(a, b, 0), a)
            torch.testing.assert_close(slerp(a, b, 1), b)
        with self.assertRaisesRegex(ValueError, "antipodal"):
            slerp(a, -a, 0.4)
        torch.testing.assert_close(slerp(a, -a, 0), a)
        torch.testing.assert_close(slerp(a, -a, 1), -a)

    def test_adaptive_and_no_preserved(self):
        import torch
        from diffmacco2.models.dac import adaptive_weights, compose, slerp
        weights = adaptive_weights(torch.tensor([[0.9, 0.1]]), torch.tensor([[True, True]]))
        self.assertEqual(weights[0, 0].item(), 0)
        self.assertGreater(weights[0, 1], weights[0, 0])
        a, b = torch.tensor([[1., 0.]]), torch.tensor([[0., 1.]])
        result = compose(a, a[:, None].expand(-1, 2, -1), b, torch.ones(1, 2))
        torch.testing.assert_close(result, slerp(a, b, 0.8))
