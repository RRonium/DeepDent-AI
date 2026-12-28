"""Score out-of-fold predictions: python -m deepdent.evaluate oof.csv

The CSV has columns id,prob where prob = P(unhealthy), predicted by a model
that never saw that scan's fold.
"""
import csv
import json
import sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .data import load_scans


def best_threshold(y, p):
    """Threshold maximising balanced accuracy."""
    u = np.unique(p)
    cand = np.r_[u[0] - 1e-6, (u[1:] + u[:-1]) / 2, u[-1] + 1e-6]
    ba = [((p[y == 1] >= t).mean() + (p[y == 0] < t).mean()) / 2 for t in cand]
    return float(cand[int(np.argmax(ba))])


def _auc_ci(y, p, g, n=1000):
    rng, ug, out = np.random.default_rng(0), np.unique(g), []
    members = [np.flatnonzero(g == k) for k in ug]
    for _ in range(n):
        i = np.concatenate([members[k] for k in rng.integers(0, len(ug), len(ug))])
        if 0 < y[i].sum() < len(i):
            out.append(roc_auc_score(y[i], p[i]))
    return [round(float(v), 3) for v in np.percentile(out, [2.5, 97.5])]


def evaluate(probs):
    scans = load_scans()
    assert set(probs) == {s.id for s in scans}, "need one prediction per scan"
    y = np.array([s.label for s in scans])
    p = np.array([probs[s.id] for s in scans], float)
    g = np.array([s.group for s in scans])
    f = np.array([s.fold for s in scans])
    old = np.array([s.id <= 230 for s in scans])
    # Each fold is thresholded with a value picked on the other folds only.
    pred = np.zeros(len(y), int)
    for k in np.unique(f):
        pred[f == k] = p[f == k] >= best_threshold(y[f != k], p[f != k])
    sens, spec = (pred[y == 1] == 1).mean(), (pred[y == 0] == 0).mean()
    r = lambda v: round(float(v), 3)
    return {
        "auc": r(roc_auc_score(y, p)), "auc_95ci": _auc_ci(y, p, g),
        "auc_per_fold": [r(roc_auc_score(y[f == k], p[f == k])) for k in np.unique(f)],
        "auc_main_source_only": r(roc_auc_score(y[old], p[old])),
        "ap_healthy": r(average_precision_score(1 - y, -p)),
        "balanced_accuracy": r((sens + spec) / 2), "accuracy": r((pred == y).mean()),
        "sensitivity_unhealthy": r(sens), "specificity_healthy": r(spec),
        "confusion": {"unhealthy_caught": int(((pred == 1) & (y == 1)).sum()),
                      "unhealthy_missed": int(((pred == 0) & (y == 1)).sum()),
                      "healthy_correct": int(((pred == 0) & (y == 0)).sum()),
                      "healthy_flagged": int(((pred == 1) & (y == 0)).sum())},
        "deploy_threshold": best_threshold(y, p),
    }


if __name__ == "__main__":
    with open(sys.argv[1]) as fh:
        print(json.dumps(evaluate({int(r["id"]): float(r["prob"]) for r in csv.DictReader(fh)}), indent=2))
