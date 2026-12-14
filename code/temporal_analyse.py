"""Aggregate temporal-validation runs: seed-averaged predictions, PSU-bootstrap CIs,
paired design/model contrasts, calibration-in-the-large, and intercept recalibration
with n labelled students from the new wave."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, str(Path(__file__).parent))
from metrics import ece, calib_slope_intercept, cluster_bootstrap, paired_cluster_bootstrap_diff

R = Path(sys.argv[1] if len(sys.argv) > 1 else "../results_temporal")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "../results_temporal_summary"); OUT.mkdir(exist_ok=True)
df = pd.read_parquet("../harmonised.parquet"); df = df[df.suic_ideation.notna()]
runs = pd.DataFrame([json.load(open(f)) for f in R.glob("tmp_*.json")])
runs.to_csv(OUT / "temporal_runs.csv", index=False)
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
rows, preds = [], {}
for (tgt, des, m), g in runs.groupby(["target", "design", "model"]):
    te = df[df.survey == tgt]; y = te.suic_ideation.astype(int).to_numpy(); w = te.weight.to_numpy()
    w = np.where(np.isfinite(w), w, np.nanmean(w))
    cl = te.psu.fillna("NA").astype(str).to_numpy()
    p = np.mean([np.load(R / f"pred_{tgt}_{des}_{m}_s{s}.npy") for s in sorted(g.seed)], axis=0)
    preds[(tgt, des, m)] = (y, p, cl, w)
    lo, hi = cluster_bootstrap(y, p, cl, B=1000, seed=0)
    sl, ic = calib_slope_intercept(y, p)
    rows.append(dict(target=tgt, design=des, model=m, seeds=len(g), auroc=roc_auc_score(y, p), lo=lo, hi=hi,
                     auroc_seed_sd=g.auroc.std(), ece=ece(y, p), slope=sl,
                     obs_prev=float(np.average(y, weights=w)), mean_pred=float(np.average(p, weights=w)),
                     n_train=int(g.n_train.iloc[0])))
summ = pd.DataFrame(rows); summ["citl"] = summ.obs_prev - summ.mean_pred
summ.to_csv(OUT / "temporal_summary.csv", index=False); print(summ.round(3).to_string())

con = []
def contrast(tgt, a, b, label):
    if a in preds and b in preds:
        y, p1, cl, _ = preds[a]; _, p2, _, _ = preds[b]
        d, lo, hi, pv = paired_cluster_bootstrap_diff(y, p1, p2, cl, B=1000, seed=1)
        con.append(dict(target=tgt, contrast=label, diff=d, lo=lo, hi=hi, p=pv))
for tgt in summ.target.unique():
    for m in summ.model.unique():
        contrast(tgt, (tgt, "pooled", m), (tgt, "nohist", m), f"{m}: pooled-nohist")
        contrast(tgt, (tgt, "pooled", m), (tgt, "ownwave", m), f"{m}: pooled-ownwave")
    for d in ["pooled", "nohist"]:
        for b in ["XGBoost", "LightGBM", "LogReg"]:
            contrast(tgt, (tgt, d, "GIST"), (tgt, d, b), f"{d}: GIST-{b}")
        contrast(tgt, (tgt, d, "XGBoost+mask"), (tgt, d, "XGBoost"), f"{d}: XGB+mask-XGB")
con = pd.DataFrame(con); con.to_csv(OUT / "temporal_contrasts.csv", index=False); print(con.round(4).to_string())

# intercept / logistic recalibration with n labelled students from the new wave
rec = []
for (tgt, des, m), (y, p, cl, w) in preds.items():
    if des != "pooled": continue
    for n in [100, 200, 500]:
        rng = np.random.default_rng(7)
        for r in range(200):
            idx = rng.permutation(len(y)); a, b = idx[:n], idx[n:]
            if y[a].min() == y[a].max(): continue
            off = lg(p[a]); lr = LogisticRegression(C=1e6, max_iter=500)
            # intercept-only: shift logit by mean difference fitted by 1-D Newton on offset model
            delta = 0.0
            for _ in range(25):
                q = 1 / (1 + np.exp(-(off + delta))); g_ = (y[a] - q).sum(); h = (q * (1 - q)).sum()
                delta += g_ / max(h, 1e-9)
            pb = 1 / (1 + np.exp(-(lg(p[b]) + delta)))
            lr.fit(off[:, None], y[a]); pf = lr.predict_proba(lg(p[b])[:, None])[:, 1]
            rec.append(dict(target=tgt, model=m, n=n, rep=r, ece_raw=ece(y[b], p[b]), ece_icpt=ece(y[b], pb),
                            ece_logit=ece(y[b], pf), citl_raw=y[b].mean() - p[b].mean(), citl_icpt=y[b].mean() - pb.mean(),
                            auroc=roc_auc_score(y[b], p[b])))
rec = pd.DataFrame(rec)
rs = rec.groupby(["target", "model", "n"]).agg(ece_raw=("ece_raw", "median"), ece_icpt=("ece_icpt", "median"),
     ece_icpt_q90=("ece_icpt", lambda s: s.quantile(.9)), ece_logit=("ece_logit", "median"),
     citl_raw=("citl_raw", "median"), citl_icpt=("citl_icpt", "median")).reset_index()
rs.to_csv(OUT / "temporal_recal.csv", index=False); print(rs.round(4).to_string())
