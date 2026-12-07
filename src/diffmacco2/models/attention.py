"""Eq10 computed as normalized key gates, without taking log(0)."""
import torch


def gated_attention_weights(scores, key_keep):
    """softmax(scores + log(keep)) = softmax(scores)*keep / sum(...).

    Forward is exact key removal at keep=0. Backward differentiates the
    continuous gate extension, including at removed keys, then follows the
    PSM straight-through estimator. IMPLEMENTATION_CHOICE: this boundary
    derivative is not an author-code-verified estimator.
    CLS is gate 1, so an all-patch-masked sequence still has a visible key.
    """
    if scores.ndim != 4 or key_keep.shape != (scores.shape[0], scores.shape[-1]):
        raise ValueError("Expected scores[B,H,Q,K] and key_keep[B,K]")
    if not torch.isfinite(scores).all() or not torch.isfinite(key_keep).all():
        raise FloatingPointError("Nonfinite gated attention input")
    if ((key_keep < 0) | (key_keep > 1)).any() or not (key_keep[:, 0] == 1).all():
        raise ValueError("Keep gates must be in [0,1] with unmasked CLS")
    base = scores.softmax(dim=-1)
    weighted = base * key_keep[:, None, None, :]
    denominator = weighted.sum(dim=-1, keepdim=True)
    if (denominator <= 0).any():
        raise FloatingPointError("Visible attention mass underflow; inspect attention logits")
    return weighted / denominator
