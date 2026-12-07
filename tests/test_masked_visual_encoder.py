import unittest
from helpers import TORCH


@unittest.skipUnless(TORCH, "PyTorch unavailable")
class MaskedTests(unittest.TestCase):
    def test_mask_propagation_and_attention(self):
        import torch
        from diffmacco2.models.masked_visual_encoder import patch_mask, attention_keep
        from diffmacco2.models.attention import gated_attention_weights
        mask = torch.tensor([[1., 0., 0., 0.]], requires_grad=True)
        patches = patch_mask(mask, 4, 2)
        self.assertEqual(patches[0].nonzero().flatten().tolist(), [0, 1, 4, 5])
        keep = attention_keep(patches)
        weights = gated_attention_weights(torch.zeros(1, 1, 1, 17), keep)
        self.assertEqual(keep[0, 0].item(), 1)
        self.assertEqual(weights[0, 0, 0, 1].item(), 0)
        keep.sum().backward()
        self.assertTrue(torch.isfinite(mask.grad).all())
        self.assertGreater(mask.grad.abs().sum().item(), 0)

    def test_no_mask_matches_and_hidden_keys_invariant(self):
        import torch
        from helpers import tiny_backbone
        from diffmacco2.models.masked_visual_encoder import attention_keep
        b = tiny_backbone().eval()
        tokens = b.image_tokens(torch.randn(1, 3, 8, 8))
        torch.testing.assert_close(b.encode_tokens(tokens), b.encode_tokens(tokens, attention_keep(torch.zeros(1, 16))), rtol=1e-5, atol=1e-5)
        mask = torch.zeros(1, 16)
        mask[:, 0] = 1
        altered = tokens.clone()
        altered[:, 1] = torch.randn_like(altered[:, 1]) * 50
        torch.testing.assert_close(b.encode_tokens(tokens, attention_keep(mask)), b.encode_tokens(altered, attention_keep(mask)), rtol=1e-5, atol=1e-5)
