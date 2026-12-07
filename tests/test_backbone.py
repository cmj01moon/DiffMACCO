import unittest
from helpers import TORCH


@unittest.skipUnless(TORCH, "PyTorch unavailable")
class BackboneTests(unittest.TestCase):
    def test_strict_checkpoint_shape_and_keys(self):
        import torch
        from diffmacco2.backbones.clip_l14 import strict_load
        model = torch.nn.Linear(3, 2)
        report = strict_load(model, {"module." + k: v.clone() for k, v in model.state_dict().items()})
        self.assertEqual(report["missing_keys"], [])
        for bad in ({"weight": torch.zeros(2, 3)}, {"weight": torch.zeros(2, 4), "bias": torch.zeros(2)},
                    dict(model.state_dict(), extra=torch.zeros(1))):
            with self.assertRaises(ValueError):
                strict_load(model, bad)

    def test_architecture_rejects_tiny_and_optimizer_scope(self):
        import torch
        from helpers import tiny_model
        from diffmacco2.backbones.clip_l14 import validate_architecture, configure_finetuning
        from diffmacco2.utils.diagnostics import validate_optimizer
        model = tiny_model()
        with self.assertRaises(ValueError):
            validate_architecture(model.backbone.clip)
        scope = dict(model.config["finetune"], visual_blocks=1, text_blocks=2)
        configure_finetuning(model.backbone.clip, scope)
        blocks = model.backbone.clip.visual.transformer.resblocks
        self.assertFalse(any(p.requires_grad for p in blocks[0].parameters()))
        self.assertTrue(all(p.requires_grad for p in blocks[1].parameters()))
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
        validate_optimizer(model, opt)
        opt.param_groups[0]["params"].append(opt.param_groups[0]["params"][0])
        with self.assertRaises(ValueError):
            validate_optimizer(model, opt)
