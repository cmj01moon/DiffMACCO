"""Pure Python official metric definitions; outputs are percentages."""


def recall(rankings, targets, k):
    if not rankings or len(rankings) != len(targets) or any(len(t) != 1 for t in targets):
        raise ValueError("Recall requires one target per query")
    return 100 * sum(bool(set(r[:k]) & set(t)) for r, t in zip(rankings, targets)) / len(rankings)


def average_precision(ranking, targets, k):
    relevant = set(targets)
    if not relevant or len(set(ranking)) != len(ranking):
        raise ValueError("AP requires ground truth and unique ranked IDs")
    hits, score = 0, 0.0
    for rank, item in enumerate(ranking[:k], 1):
        if item in relevant:
            hits += 1
            score += hits / rank
    return score / min(len(relevant), k)


def evaluate_metrics(benchmark, rankings, targets, subsets=None):
    if benchmark not in ("fashioniq", "cirr", "circo"):
        raise ValueError("Unknown benchmark")
    if len(rankings) != len(targets) or not rankings:
        raise ValueError("Query/target count mismatch")
    if benchmark == "circo":
        return {f"mAP@{k}": 100 * sum(average_precision(r, t, k) for r, t in zip(rankings, targets)) / len(rankings)
                for k in (5, 10, 25, 50)}
    ks = (10, 50) if benchmark == "fashioniq" else (1, 5, 10, 50)
    result = {f"R@{k}": recall(rankings, targets, k) for k in ks}
    if benchmark == "cirr":
        if subsets is None:
            raise ValueError("CIRR subset rankings required")
        result.update({f"R_subset@{k}": recall(subsets, targets, k) for k in (1, 2, 3)})
    return result


def fashioniq_average(category_metrics):
    if set(category_metrics) != {"dress", "shirt", "toptee"}:
        raise ValueError("All three FashionIQ categories required for category average")
    return {key: sum(m[key] for m in category_metrics.values()) / 3 for key in ("R@10", "R@50")}
