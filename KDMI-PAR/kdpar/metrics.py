"""All metrics are fractions. Threshold once, then average per example."""
import numpy as np


def pedestrian_metrics(labels, probabilities, threshold=0.45):
    labels = np.asarray(labels)
    scores = np.asarray(probabilities)
    if labels.ndim != 2 or not labels.size or scores.shape != labels.shape:
        raise ValueError("Expected nonempty [examples, attributes] arrays")
    if not np.isin(labels, [0, 1]).all() or not np.isfinite(scores).all():
        raise ValueError("Invalid labels or probabilities")
    gt = labels == 1
    pred = scores > threshold
    tp = gt & pred
    eps = 1e-20
    tpr = tp.sum(0) / (gt.sum(0) + eps)
    tnr = (~gt & ~pred).sum(0) / ((~gt).sum(0) + eps)
    intersection = tp.sum(1)
    accuracy = intersection / ((gt | pred).sum(1) + eps)
    precision = intersection / (pred.sum(1) + eps)
    recall = intersection / (gt.sum(1) + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    return {
        k: float(v.mean())
        for k, v in {
            "ma": (tpr + tnr) / 2,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }.items()
    }


def improves(metrics, best):
    return best is None or metrics["f1"] > best["metrics"]["f1"]
