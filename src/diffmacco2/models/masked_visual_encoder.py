import torch
from .css import spatial_groups


def patch_mask(superpatch_mask, grid=16, size=4):
    groups = torch.tensor(spatial_groups(grid, size), device=superpatch_mask.device)
    if superpatch_mask.shape[1] != groups.shape[0]:
        raise ValueError("Mask/superpatch count mismatch")
    inverse = torch.empty(grid * grid, dtype=torch.long, device=superpatch_mask.device)
    inverse[groups.flatten()] = torch.arange(len(groups), device=groups.device).repeat_interleave(size * size)
    return superpatch_mask[:, inverse]


def attention_keep(mask):
    """Eq10 visibility gates, including permanently visible CLS.

    Passed to normalized gated attention, algebraically equivalent to the
    logarithmic key bias without the log(0)/mismatched-surrogate problem.
    """
    if not torch.isfinite(mask).all() or ((mask < 0) | (mask > 1)).any():
        raise ValueError("Mask must be finite in [0,1], 1=removed")
    return torch.cat((torch.ones_like(mask[:, :1]), 1 - mask), dim=1)


def masked_visual_features(backbone, images, mask, size=4):
    return backbone.encode_tokens(backbone.image_tokens(images),
                                  attention_keep(patch_mask(mask, backbone.grid, size)))
