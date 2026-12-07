import torch
from torch.nn import functional as F


def alignment_loss(composed, original, tau):
    if tau <= 0:
        raise ValueError("Contrastive tau must be positive")
    scores = F.normalize(composed, dim=-1) @ F.normalize(original, dim=-1).T / tau
    return F.cross_entropy(scores, torch.arange(len(scores), device=scores.device))


def difference_loss(similarity, salience, mask):
    indices = salience.argmax(dim=1)
    selected = similarity[torch.arange(len(indices), device=indices.device), indices]
    count = mask.sum(-1)
    # Eq19 negative sign. IMPLEMENTATION_CHOICE: zero removed -> differentiable zero.
    per_sample = -(selected * mask).sum(-1) / count.clamp_min(1)
    return torch.where(count > 0, per_sample, per_sample * 0).mean()


def ratio_loss(mask, rho=0.7):
    return ((mask.mean(-1) - rho) ** 2).mean()


def all_losses(composed, original, psm, tau, rho=0.7):
    losses = {"L_align": alignment_loss(composed, original, tau),
              "L_diff": difference_loss(psm["similarity"], psm["salience"], psm["mask"]),
              "L_ratio": ratio_loss(psm["mask"], rho)}
    losses["L_total"] = sum(losses.values())
    if not all(torch.isfinite(value).all() for value in losses.values()):
        raise FloatingPointError("Nonfinite DiffComp loss")
    return losses
