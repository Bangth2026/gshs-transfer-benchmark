"""Exploratory (post hoc, added after the main results showed miscalibration in Viet Nam):
unsupervised prior-shift correction of transferred risk scores (Saerens, Latinne & Decaestecker, 2002 EM).
Uses only unlabeled target inputs; target labels are used for evaluation only."""
import argparse, glob
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from metrics import ece, calib_slope_intercept

def em_prior(p, pi_s, iters=200, tol=1e-8):
    pi_t = pi_s
    for _ in range(iters):
        w1, w0 = pi_t / pi_s, (1 - pi_t) / (1 - pi_s)
        q = w1 * p / (w1 * p + w0 * (1 - p))
        new = q.mean()
        if abs(new - pi_t) < tol: break
        pi_t = new
    return q, pi_t

ap = argparse.ArgumentParser(); ap.add_argument("--results"); ap.add_argument("--data"); ap.add_argument("--target", default="suic_ideation")
a = ap.parse_args()
df = pd.read_parquet(a.data); df = df[df[a.target].notna()]
rows = []
for f in sorted(glob.glob(f"{a.results}/pred_{a.target}_*_s*.npy")):
    tc, model, seed = Path(f).stem.split("_")[3], "_".join(Path(f).stem.split("_")[4:-1]), Path(f).stem.split("_")[-1]
    y = df[df.country == tc][a.target].astype(int).to_numpy(); p = np.clip(np.load(f), 1e-6, 1 - 1e-6)
    src = df[df.country != tc]; pi_s = src[a.target].mean()   # source prevalence (training prior proxy)
    q, pi_hat = em_prior(p, pi_s)
    s0, i0 = calib_slope_intercept(y, p); s1, i1 = calib_slope_intercept(y, q)
    rows.append(dict(test_country=tc, model=model, seed=seed, prev_true=y.mean(), prev_pred_mean=p.mean(), prev_em=pi_hat,
                     ece_before=ece(y, p), ece_after=ece(y, q), cal_int_before=i0, cal_int_after=i1,
                     brier_before=np.mean((p - y) ** 2), brier_after=np.mean((q - y) ** 2), auroc=roc_auc_score(y, p)))
out = pd.DataFrame(rows); out.to_csv(f"{a.results}/label_shift_{a.target}.csv", index=False)
print(out.groupby(["test_country", "model"])[["prev_true", "prev_pred_mean", "prev_em", "ece_before", "ece_after", "cal_int_before", "cal_int_after", "brier_before", "brier_after"]].mean().round(4).to_string())
