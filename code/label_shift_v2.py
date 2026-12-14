"""Revision of the unsupervised prior-shift analysis (reviewer F3).
For each target and seed: train on source countries (early stopping on half of the PSUs of the two
validation countries), recalibrate on that half (BCTS; for a binary outcome, logistic recalibration of
the logit with temperature and bias), then estimate the target prior with
  (a) EM (Saerens et al. 2002) with the calibrated posteriors and the calibration-set prior, and
  (b) BBSE (Lipton et al. 2018), soft-confusion version, using class-conditional mean scores on the
      other half of the validation PSUs.
Sanity check: the same estimators on the held-out source half resampled to known prevalences 0.05 and 0.25."""
import argparse, json, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
import run_loco as R
from metrics import ece

lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
sig = lambda z: 1 / (1 + np.exp(-z))

def em(p, pi_s, iters=1000, tol=1e-10):
    pi = pi_s
    for _ in range(iters):
        q = pi / pi_s * p / (pi / pi_s * p + (1 - pi) / (1 - pi_s) * (1 - p)); new = q.mean()
        if abs(new - pi) < tol: break
        pi = new
    return pi, q

def bbse(p_t, p_h, y_h):
    mu1, mu0 = p_h[y_h == 1].mean(), p_h[y_h == 0].mean()
    return float(np.clip((p_t.mean() - mu0) / (mu1 - mu0), 1e-4, 1 - 1e-4))

def shift(p, pi_s, pi_t):
    return pi_t / pi_s * p / (pi_t / pi_s * p + (1 - pi_t) / (1 - pi_s) * (1 - p))

ap = argparse.ArgumentParser(); ap.add_argument("--targets", nargs="+", default=["KHM", "VNM"])
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2]); ap.add_argument("--models", nargs="+", default=["XGBoost", "LogReg"])
ap.add_argument("--out", default="../results_rev/label_shift_v2.csv"); a = ap.parse_args()
df = pd.read_parquet("../harmonised.parquet"); df = df[df.suic_ideation.notna()].copy(); df["y"] = df.suic_ideation.astype(int)
feats = R.feature_list("suic_ideation", df); countries = sorted(df.country.unique()); rows = []
for tc in a.targets:
    te = df[df.country == tc]; yt = te.y.to_numpy()
    for seed in a.seeds:
        trc, vac = R.split_validation([c for c in countries if c != tc], seed)
        tr, va = df[df.country.isin(trc)], df[df.country.isin(vac)]
        psu = (va.country + "_" + va.psu.fillna("NA").astype(str)).to_numpy(); up = np.unique(psu)
        rng = np.random.default_rng(seed); half = set(rng.choice(up, len(up) // 2, replace=False))
        m_cal = np.array([u in half for u in psu]); cal, hold = va[m_cal], va[~m_cal]
        for m in a.models:
            allp = R.train_classical(m, tr, cal, pd.concat([cal, hold, te]), feats, seed)
            pc, ph, pt = allp[:len(cal)], allp[len(cal):len(cal) + len(hold)], allp[len(cal) + len(hold):]
            rc = LogisticRegression(C=1e6).fit(lg(pc)[:, None], cal.y)        # BCTS (binary): temperature + bias
            f = lambda p: rc.predict_proba(lg(p)[:, None])[:, 1]
            pc2, ph2, pt2 = f(pc), f(ph), f(pt); pi_s = cal.y.mean(); yh = hold.y.to_numpy()
            # sanity: resample the held-out source half to known prevalences
            for target_prev in (0.05, 0.25):
                r2 = np.random.default_rng(100 + seed); pos, neg = np.where(yh == 1)[0], np.where(yh == 0)[0]
                n = len(yh); k1 = int(round(target_prev * n))
                idx = np.concatenate([r2.choice(pos, k1), r2.choice(neg, n - k1)])
                rows.append(dict(target=tc, seed=seed, model=m, setting=f"simulated source shift to {target_prev}", true_prev=yh[idx].mean(),
                                 pi_source=pi_s, mean_pred=ph2[idx].mean(), em_prior=em(ph2[idx], pi_s)[0], bbse_prior=bbse(ph2[idx], ph2, yh)))
            pe, qe = em(pt2, pi_s); pb = bbse(pt2, ph2, yh); qb = shift(pt2, pi_s, pb)
            rows.append(dict(target=tc, seed=seed, model=m, setting="target country", true_prev=yt.mean(), pi_source=pi_s, mean_pred=pt2.mean(),
                             em_prior=pe, bbse_prior=pb, ece_raw=ece(yt, pt), ece_bcts=ece(yt, pt2), ece_em=ece(yt, qe), ece_bbse=ece(yt, qb)))
            print(rows[-3:], flush=True)
pd.DataFrame(rows).to_csv(a.out, index=False)
out = pd.DataFrame(rows)
print(out.groupby(["target", "model", "setting"]).mean(numeric_only=True).round(3).to_string())
