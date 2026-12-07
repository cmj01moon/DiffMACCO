import unittest
from unittest.mock import patch
from helpers import TORCH, EVIDENCE


@unittest.skipUnless(TORCH, "PyTorch unavailable")
class MaskGradientTests(unittest.TestCase):
    def test_hard_forward_matches_log_bias_and_all_masked_cls(self):
        import torch
        from diffmacco2.models.attention import gated_attention_weights
        torch.random.default_generator.manual_seed(3)
        scores = torch.randn(2, 2, 4, 5, dtype=torch.float64)
        keep = torch.tensor([[1., 0., 1., 0., 1.], [1., 0., 0., 0., 0.]], dtype=torch.float64)
        expected = (scores + keep.log()[:, None, None]).softmax(-1)
        actual = gated_attention_weights(scores, keep)
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(actual[1, ..., 0], torch.ones(2, 4, dtype=torch.float64))
        self.assertEqual(actual[0, ..., 1].abs().sum().item(), 0)

    def test_removed_gate_gradient_oracle_and_legacy_regression(self):
        import torch
        from diffmacco2.models.attention import gated_attention_weights
        from diffmacco2.models.masked_visual_encoder import attention_keep
        scores = torch.zeros(1, 1, 1, 3, dtype=torch.float64)
        values = torch.tensor([0., 3., 4.], dtype=torch.float64)
        mask = torch.tensor([[1., 0.]], dtype=torch.float64, requires_grad=True)
        def output(m):
            return (gated_attention_weights(scores, attention_keep(m)) * values).sum()
        value = output(mask)
        gradient = torch.autograd.grad(value, mask)[0]
        self.assertAlmostEqual(gradient[0, 0].item(), -0.5, places=10)
        perturbed = mask.detach().clone()
        h = 1e-6
        perturbed[0, 0] -= h
        finite_difference = (value.item() - output(perturbed).item()) / h
        self.assertAlmostEqual(gradient[0, 0].item(), finite_difference, places=5)
        keep = attention_keep(mask)
        soft = (keep + 1e-4).log()
        hard = torch.where(keep > 0.5, torch.zeros_like(keep), torch.full_like(keep, -80))
        legacy = (scores + (hard + soft - soft.detach())[:, None, None]).softmax(-1)
        legacy_gradient = torch.autograd.grad((legacy * values).sum(), mask)[0][0, 0].item()
        self.assertLess(abs(legacy_gradient), 1e-25)
        EVIDENCE["mask_gradient"] = {"legacy_removed_gradient": legacy_gradient,
                                    "new_removed_gradient": gradient[0, 0].item(),
                                    "one_sided_finite_difference": finite_difference}

    def test_continuous_gate_gradcheck(self):
        import torch
        from diffmacco2.models.attention import gated_attention_weights
        from diffmacco2.models.masked_visual_encoder import attention_keep
        scores = torch.randn(1, 2, 2, 3, dtype=torch.float64, requires_grad=True)
        mask = torch.tensor([[0.25, 0.6]], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda s, m: gated_attention_weights(s, attention_keep(m)), (scores, mask)))

    def test_alignment_to_psm_through_masked_encoder_only(self):
        import torch
        from helpers import tiny_backbone
        from diffmacco2.models.psm import PSM
        from diffmacco2.models.masked_visual_encoder import masked_visual_features
        from diffmacco2.models.dac import compose
        from diffmacco2.models.losses import alignment_loss
        torch.random.default_generator.manual_seed(17)
        b = tiny_backbone().double().requires_grad_(False)
        psm = PSM().double()
        images = torch.randn(2, 3, 8, 8, dtype=torch.float64)
        local = torch.randn(2, 4, 8, dtype=torch.float64)
        phrases = torch.randn(2, 2, 8, dtype=torch.float64)
        text = torch.randn(2, 8, dtype=torch.float64)
        target = b.encode_image(images).detach()

        def fixed_st(logits, tau, hard, dim):
            soft = (logits / tau).softmax(dim)
            removed = torch.tensor([[1, 0, 1, 0], [0, 1, 0, 1]])
            discrete = torch.stack((removed, 1 - removed), -1).to(soft)
            return discrete + soft - soft.detach()

        with patch("diffmacco2.models.psm.F.gumbel_softmax", side_effect=fixed_st):
            selection = psm(phrases, local, torch.ones(2, 2, dtype=torch.bool), 1.0)
        mask = selection["mask"]
        mask.retain_grad()
        differentiated = masked_visual_features(b, images, mask, size=2)
        # No direct mask use in DAC, no L_diff or L_ratio, no trainable encoders:
        # the ONLY route to PSM is alignment -> differentiated encoder -> mask.
        composed = compose(differentiated, local, text, mask=None)
        loss = alignment_loss(composed, target, tau=1.0)
        loss.backward()
        removed_grad = mask.grad[mask.detach() > 0.5].abs()
        self.assertTrue(torch.isfinite(removed_grad).all())
        self.assertGreater(removed_grad.max().item(), 1e-10)
        for parameter in psm.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().item(), 1e-10)
        self.assertTrue(all(p.grad is None for p in b.parameters()))
        EVIDENCE["isolated_alignment"] = {"removed_mask_gradient_max": removed_grad.max().item(),
                                         "psm_scale_gradient": psm.scale.grad.item(),
                                         "psm_bias_gradient": psm.bias.grad.item()}
