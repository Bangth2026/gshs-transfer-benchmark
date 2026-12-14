"""Discrimination and calibration metrics with PSU-cluster bootstrap CIs."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def ece(y, p, bins: int = 10) -> float:
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(tot)


def calib_slope_intercept(y, p):
    """Logistic recalibration: logit(P(y=1)) = a + b * logit(p)."""
    from sklearn.linear_model import LogisticRegression
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(lp[:, None], y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def all_metrics(y, p, w=None) -> dict:
    slope, icpt = calib_slope_intercept(y, p)
    out = {"auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p),
           "brier": brier_score_loss(y, p), "ece": ece(y, p),
           "cal_slope": slope, "cal_intercept": icpt, "prevalence": float(y.mean()), "n": int(len(y))}
    if w is not None and np.isfinite(w).all():
        out["auroc_weighted"] = roc_auc_score(y, p, sample_weight=w)
    return out


def cluster_bootstrap(y, p, clusters, B: int = 1000, seed: int = 0, fn=roc_auc_score):
    """95% CI by resampling primary sampling units (schools/classes) with replacement."""
    rng = np.random.default_rng(seed)
    uc = np.unique(clusters)
    groups = {c: np.where(clusters == c)[0] for c in uc}
    stats = []
    for _ in range(B):
        take = rng.choice(uc, size=len(uc), replace=True)
        idx = np.concatenate([groups[c] for c in take])
        if y[idx].min() == y[idx].max():
            continue
        stats.append(fn(y[idx], p[idx]))
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def paired_cluster_bootstrap_diff(y, p1, p2, clusters, B: int = 1000, seed: int = 0, fn=roc_auc_score):
    """Difference fn(p1)-fn(p2), CI and two-sided bootstrap p-value, resampling PSUs."""
    rng = np.random.default_rng(seed)
    uc = np.unique(clusters)
    groups = {c: np.where(clusters == c)[0] for c in uc}
    diffs = []
    for _ in range(B):
        take = rng.choice(uc, size=len(uc), replace=True)
        idx = np.concatenate([groups[c] for c in take])
        if y[idx].min() == y[idx].max():
            continue
        diffs.append(fn(y[idx], p1[idx]) - fn(y[idx], p2[idx]))
    diffs = np.array(diffs)
    obs = fn(y, p1) - fn(y, p2)
    pval = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return float(obs), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)), float(min(pval, 1.0))
