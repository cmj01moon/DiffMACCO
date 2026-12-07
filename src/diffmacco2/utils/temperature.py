import math


def scheduled_tau(progress, start=1.0, end=0.1, anneal_fraction=0.5):
    """PAPER_VERIFIED schedule; shared use in Eq8/Eq18 is an interpretation."""
    if not all(math.isfinite(x) for x in (progress, start, end, anneal_fraction)):
        raise ValueError("Nonfinite temperature input")
    if not 0 <= progress <= 1 or not 0 < end <= start or not 0 < anneal_fraction <= 1:
        raise ValueError("Invalid schedule")
    return start + (end - start) * min(progress / anneal_fraction, 1.0)
