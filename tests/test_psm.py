import unittest
from helpers import TORCH


@unittest.skipUnless(TORCH, "PyTorch unavailable")
class PSMTests(unittest.TestCase):
    def test_similarity_salience_st_gradient(self):
        import torch
        from diffmacco2.models.psm import PSM
        model = PSM()
        phrases = torch.tensor([[[1., 0.], [0., 1.], [100., 100.]]])
        patches = torch.tensor([[[1., 0.], [1., 0.]]])
        result = model(phrases, patches, torch.tensor([[True, True, False]]), 1.0)
        self.assertEqual(tuple(result["similarity"].shape), (1, 3, 2))
        self.assertGreater(result["salience"][0, 0], result["salience"][0, 1])
        self.assertEqual(result["salience"][0, 2].item(), 0)
        self.assertTrue(set(result["mask"].detach().flatten().tolist()) <= {0., 1.})
        result["mask"].sum().backward()
        self.assertTrue(torch.isfinite(model.scale.grad).all())
        self.assertGreater(model.bias.grad.abs().item(), 0)

    def test_one_means_removed_probability(self):
        import torch
        from diffmacco2.models.psm import PSM
        psm = PSM(0, 100)
        out = psm(torch.ones(1, 1, 2), torch.ones(1, 4, 2), torch.ones(1, 1, dtype=torch.bool), 1)
        self.assertEqual(out["mask"].tolist(), [[1., 1., 1., 1.]])
