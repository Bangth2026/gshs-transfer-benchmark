"""Exploratory (added after the main results): how many labelled students from the target country are
needed to recalibrate a transferred model? For k in K, draw k target students at random (R repeats),
fit logistic recalibration (intercept-only, and intercept+slope) of the seed-averaged transferred score
on those k students, and evaluate on the remaining target students. Comparator: a model trained
only on the k local students (L2 logistic regression on the harmonised items)."""
import argparse, glob
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from metrics import ece
import run_loco as R

def logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))

ap = argparse.ArgumentParser(); ap.add_argument("--results"); ap.add_argument("--data"); ap.add_argument("--target", default="suic_ideation")
ap.add_argument("--models", nargs="+", default=["GIST", "XGBoost", "LightGBM", "LogReg", "SetTransformer"])
ap.add_argument("--K", nargs="+", type=int, default=[50, 100, 200, 400]); ap.add_argument("--reps", type=int, default=200)
a = ap.parse_args()
df = pd.read_parquet(a.data); df = df[df[a.target].notna()].copy(); df["y"] = df[a.target].astype(int)
feats = R.feature_list(a.target, df)
rows = []
for tc in ["KHM", "VNM"]:
    te = df[df.country == tc].reset_index(drop=True); y = te.y.to_numpy(); n = len(y)
    P = {m: np.mean([np.load(f) for f in glob.glob(f"{a.results}/pred_{a.target}_{tc}_{m}_s*.npy")], 0) for m in a.models}
    Xloc, _ = R.tab_matrix(te, feats)
    for k in a.K:
        rng = np.random.default_rng(k)
        for r in range(a.reps):
            idx = rng.choice(n, k, replace=False); rest = np.setdiff1d(np.arange(n), idx)
            if y[idx].sum() < 2: continue
            for m, p in P.items():
                z = logit(p)
                rows.append(dict(tc=tc, k=k, rep=r, model=m, method="none", ece=ece(y[rest], p[rest]), auroc=roc_auc_score(y[rest], p[rest])))
                # intercept-only: offset so that mean predicted risk on the k students matches their observed prevalence (logit shift)
                lr = LogisticRegression(C=1e6).fit(np.zeros((k, 1)), y[idx], sample_weight=None) if False else None
                b = 0.0
                for _ in range(50):  # Newton for intercept with offset z
                    q = 1 / (1 + np.exp(-(z[idx] + b))); g = (y[idx] - q).sum(); h = (q * (1 - q)).sum(); b += g / max(h, 1e-9)
                q_rest = 1 / (1 + np.exp(-(z[rest] + b)))
                rows.append(dict(tc=tc, k=k, rep=r, model=m, method="intercept", ece=ece(y[rest], q_rest), auroc=roc_auc_score(y[rest], q_rest)))
                pl = LogisticRegression(C=1.0).fit(z[idx, None], y[idx]); q2 = pl.predict_proba(z[rest, None])[:, 1]
                rows.append(dict(tc=tc, k=k, rep=r, model=m, method="platt", ece=ece(y[rest], q2), auroc=roc_auc_score(y[rest], q2)))
            loc = LogisticRegression(C=0.1, max_iter=2000).fit(Xloc[idx], y[idx]); ql = loc.predict_proba(Xloc[rest])[:, 1]
            rows.append(dict(tc=tc, k=k, rep=r, model="LocalOnly-LogReg", method="local", ece=ece(y[rest], ql), auroc=roc_auc_score(y[rest], ql)))
out = pd.DataFrame(rows); out.to_csv(f"{a.results}/fewshot_{a.target}.csv", index=False)
s = out.groupby(["tc", "model", "method", "k"])[["ece", "auroc"]].agg(["mean", lambda v: np.percentile(v, 2.5), lambda v: np.percentile(v, 97.5)]).round(4)
s.columns = ["ece", "ece_lo", "ece_hi", "auroc", "auroc_lo", "auroc_hi"]; s.to_csv(f"{a.results}/fewshot_summary_{a.target}.csv")
print(s.reset_index().query("model in ['GIST','XGBoost','LocalOnly-LogReg']").to_string())
