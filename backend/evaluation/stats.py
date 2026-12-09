"""Accuracy statistics for the posture evaluation (numpy only, no scikit-learn).

Classification: confusion matrix, accuracy, precision, recall, specificity, F1,
balanced accuracy, Cohen's kappa, ROC AUC, Youden-optimal threshold.
Agreement with a reference angle: MAE, RMSE, bias, Bland-Altman limits,
Pearson r and ICC(2,1).
Uncertainty: bootstrap confidence intervals, resampling whole subjects when
subject ids are given (frames of one person are not independent).
"""
from __future__ import annotations

import numpy as np


def _arr(x, dtype=float):
    return np.asarray(list(x), dtype=dtype)


# ---------------------------------------------------------------------
# Binary classification (positive = bad posture)
# ---------------------------------------------------------------------
def binary_metrics(y_true, y_pred) -> dict:
    t, p = _arr(y_true, bool), _arr(y_pred, bool)
    if t.shape != p.shape:
        raise ValueError("y_true and y_pred must have the same length")
    tp = int(np.sum(t & p)); tn = int(np.sum(~t & ~p))
    fp = int(np.sum(~t & p)); fn = int(np.sum(t & ~p))
    n = tp + tn + fp + fn

    def div(a, b):
        return float(a / b) if b else float("nan")

    precision = div(tp, tp + fp)
    recall = div(tp, tp + fn)
    specificity = div(tn, tn + fp)
    f1 = div(2 * tp, 2 * tp + fp + fn)
    acc = div(tp + tn, n)
    pe = div((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn), n * n)
    kappa = div(acc - pe, 1 - pe) if n and pe != 1 else float("nan")
    return {
        "n": n, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "accuracy": acc, "precision": precision, "recall": recall,
        "specificity": specificity, "f1": f1,
        "balanced_accuracy": (recall + specificity) / 2,
        "kappa": kappa,
    }


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """1-based ranks; tied values share their average rank."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def roc_auc(y_true, scores) -> float:
    """Probability that a random bad frame scores higher than a random good one."""
    t, s = _arr(y_true, bool), _arr(scores)
    pos, neg = int(t.sum()), int((~t).sum())
    if not pos or not neg:
        return float("nan")
    r = _average_ranks(s)
    return float((r[t].sum() - pos * (pos + 1) / 2) / (pos * neg))


def youden_threshold(y_true, scores) -> dict:
    """Threshold (predict bad when score >= t) that maximises sensitivity + specificity - 1."""
    t, s = _arr(y_true, bool), _arr(scores)
    best = {"threshold": float("nan"), "youden_j": float("nan"), "recall": float("nan"),
            "specificity": float("nan")}
    if not t.any() or t.all():
        return best
    best["youden_j"] = -1.0
    for thr in np.unique(s):
        m = binary_metrics(t, s >= thr)
        j = m["recall"] + m["specificity"] - 1
        if j > best["youden_j"]:
            best = {"threshold": float(thr), "youden_j": float(j),
                    "recall": m["recall"], "specificity": m["specificity"]}
    return best


# ---------------------------------------------------------------------
# Agreement with a reference measurement (e.g. manual Kinovea angles)
# ---------------------------------------------------------------------
def icc_2_1(ratings) -> float:
    """ICC(2,1): two-way random effects, absolute agreement, single measurement
    (Shrout & Fleiss 1979). `ratings` is n targets x k raters."""
    y = np.asarray(ratings, dtype=float)
    n, k = y.shape
    if n < 2 or k < 2:
        return float("nan")
    grand = y.mean()
    ssr = k * np.sum((y.mean(axis=1) - grand) ** 2)
    ssc = n * np.sum((y.mean(axis=0) - grand) ** 2)
    sse = np.sum((y - grand) ** 2) - ssr - ssc
    msr, msc = ssr / (n - 1), ssc / (k - 1)
    mse = sse / ((n - 1) * (k - 1))
    denom = msr + (k - 1) * mse + k * (msc - mse) / n
    return float((msr - mse) / denom) if denom else float("nan")


def agreement(predicted, reference) -> dict:
    p, r = _arr(predicted), _arr(reference)
    ok = ~(np.isnan(p) | np.isnan(r))
    p, r = p[ok], r[ok]
    n = len(p)
    if n < 2:
        return {"n": n}
    d = p - r
    bias, sd = float(d.mean()), float(d.std(ddof=1))
    pearson = float(np.corrcoef(p, r)[0, 1]) if p.std() and r.std() else float("nan")
    return {
        "n": n,
        "mae": float(np.abs(d).mean()),
        "rmse": float(np.sqrt((d ** 2).mean())),
        "bias": bias,
        "loa_low": bias - 1.96 * sd,
        "loa_high": bias + 1.96 * sd,
        "pearson_r": pearson,
        "icc_2_1": icc_2_1(np.column_stack([p, r])),
    }


# ---------------------------------------------------------------------
# Bootstrap confidence intervals
# ---------------------------------------------------------------------
def bootstrap_ci(y_true, y_pred, metric: str, groups=None, n_boot: int = 1000,
                 seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile CI for one key of binary_metrics(). With `groups` (subject ids)
    whole subjects are resampled, so one person's many frames count once."""
    t, p = _arr(y_true, bool), _arr(y_pred, bool)
    rng = np.random.default_rng(seed)
    if groups is None:
        clusters = [np.array([i]) for i in range(len(t))]
    else:
        g = np.asarray(list(groups), dtype=object)
        clusters = [np.flatnonzero(g == u) for u in dict.fromkeys(g)]
    if len(clusters) < 2:
        return float("nan"), float("nan")
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([clusters[i] for i in rng.integers(0, len(clusters), len(clusters))])
        v = binary_metrics(t[idx], p[idx])[metric]
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    a = (1 - level) / 2 * 100
    return float(np.percentile(vals, a)), float(np.percentile(vals, 100 - a))
