import torch
from torch.nn import functional as F


def slerp(visual, text, weight, eps=1e-6):
    """Eq12/15, weight=0 visual, weight=1 text.

    Eq12/15 use the ORIGINAL features as summands, not unit endpoints.
    Normalize only for the angle. Near-parallel uses the theta->0 linear
    limit (without output normalization). Undefined/near-antipodal interior
    interpolation fails explicitly; no arbitrary great-circle direction.
    """
    if not torch.isfinite(visual).all() or not torch.isfinite(text).all():
        raise FloatingPointError("Nonfinite Slerp input")
    if (visual.norm(dim=-1) < eps).any() or (text.norm(dim=-1) < eps).any():
        raise ValueError("Slerp requires nonzero vectors")
    a, b = torch.broadcast_tensors(visual, text)
    w = torch.as_tensor(weight, device=a.device, dtype=a.dtype)
    if not torch.isfinite(w).all() or ((w < 0) | (w > 1)).any():
        raise ValueError("Slerp weight outside [0,1]")
    if w.ndim == a.ndim - 1:
        w = w.unsqueeze(-1)
    dot = (F.normalize(a, dim=-1) * F.normalize(b, dim=-1)).sum(-1, keepdim=True).clamp(-1, 1)
    eps = max(eps, torch.finfo(a.dtype).eps)
    if ((dot <= -1 + eps) & (w > 0) & (w < 1)).any():
        raise ValueError("Slerp near-antipodal interior interpolation is undefined/ill-conditioned")
    # Clamp even inactive branches: torch.where must not backpropagate NaNs
    # from acos(+-1). Ordinary angles are unaffected outside this tolerance.
    theta = torch.acos(dot.clamp(-1 + eps, 1 - eps))
    ordinary = (torch.sin((1 - w) * theta) * a + torch.sin(w * theta) * b) / torch.sin(theta)
    parallel = (1 - w) * a + w * b
    result = torch.where(dot >= 1 - eps, parallel, ordinary)
    result = torch.where(w == 0, a, torch.where(w == 1, b, result))
    if not torch.isfinite(result).all():
        raise FloatingPointError("Nonfinite Slerp output")
    return result


def adaptive_weights(similarity, preserved, rho_base=0.8):
    # SOURCE_CONSISTENT_INTERPRETATION: Eq14 maximum over preserved regions.
    maximum = similarity.masked_fill(~preserved, -torch.inf).max(-1, keepdim=True).values
    maximum = torch.where(preserved.any(-1, keepdim=True), maximum, torch.zeros_like(maximum))
    return rho_base * (1 - torch.exp((similarity - maximum).clamp(max=0)))


def compose(global_image, superpatches, text, mask=None, rho_base=0.8, phi=0.4):
    if mask is None:
        mask = superpatches.new_zeros(superpatches.shape[:2])
    keep = 1 - mask
    similarity = (F.normalize(superpatches, dim=-1) * F.normalize(text, dim=-1)[:, None]).sum(-1)
    weights = adaptive_weights(similarity, keep.detach() > 0.5, rho_base)
    local = slerp(superpatches, text[:, None], weights)
    global_fused = slerp(global_image, text, rho_base)
    count = keep.sum(-1, keepdim=True)
    local_mean = (local * keep[..., None]).sum(1) / count.clamp_min(1)
    fused = phi * local_mean + (1 - phi) * global_fused
    # IMPLEMENTATION_CHOICE: no preserved region -> global-only, explicitly documented.
    fused = torch.where(count > 0, fused, global_fused)
    if not torch.isfinite(fused).all():
        raise FloatingPointError("Nonfinite DAC output")
    return fused
