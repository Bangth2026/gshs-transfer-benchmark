"""Aggregate per-run JSON results; paired PSU-bootstrap tests of GIST vs each baseline (seed-averaged predictions)."""
import argparse, glob, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from metrics import paired_cluster_bootstrap_diff, all_metrics, cluster_bootstrap

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True); ap.add_argument("--data", required=True)
ap.add_argument("--target", default="suic_ideation"); ap.add_argument("--ref", default="GIST")
ap.add_argument("--B", type=int, default=2000)
a = ap.parse_args()
R = Path(a.results)
runs = pd.DataFrame([json.load(open(f)) for f in glob.glob(str(R / f"run_{a.target}_*.json"))])
cols = ["auroc", "auprc", "brier", "ece", "cal_slope", "cal_intercept", "auroc_weighted"]
summ = runs.groupby(["test_country", "model"])[cols].agg(["mean", "std"]).round(4)
summ.to_csv(R / f"summary_seeds_{a.target}.csv"); print(summ[[("auroc", "mean"), ("auroc", "std"), ("auprc", "mean"), ("brier", "mean"), ("ece", "mean")]])

df = pd.read_parquet(a.data); df = df[df[a.target].notna()]
rows = []
for tc in sorted(runs.test_country.unique()):
    te = df[df.country == tc]; y = te[a.target].astype(int).to_numpy(); cl = te.psu.fillna("NA").astype(str).to_numpy()
    ens = {}
    for m in runs[runs.test_country == tc].model.unique():
        fs = sorted(glob.glob(str(R / f"pred_{a.target}_{tc}_{m}_s*.npy")))
        ens[m] = np.mean([np.load(f) for f in fs], 0); 
        met = all_metrics(y, ens[m]); lo, hi = cluster_bootstrap(y, ens[m], cl, B=a.B)
        rows.append(dict(test_country=tc, model=m, n_seeds=len(fs), **{k: round(v, 4) for k, v in met.items() if isinstance(v, float)}, auroc_lo=round(lo, 4), auroc_hi=round(hi, 4)))
    if a.ref in ens:
        for m, p in ens.items():
            if m == a.ref: continue
            d, lo, hi, pv = paired_cluster_bootstrap_diff(y, ens[a.ref], p, cl, B=a.B)
            d2, lo2, hi2, pv2 = paired_cluster_bootstrap_diff(y, ens[a.ref], p, cl, B=a.B, fn=average_precision_score)
            rows.append(dict(test_country=tc, model=f"{a.ref} - {m}", d_auroc=round(d, 4), d_lo=round(lo, 4), d_hi=round(hi, 4), p_auroc=round(pv, 4),
                             d_auprc=round(d2, 4), d2_lo=round(lo2, 4), d2_hi=round(hi2, 4), p_auprc=round(pv2, 4)))
out = pd.DataFrame(rows); out.to_csv(R / f"ensemble_and_tests_{a.target}.csv", index=False); print(out.to_string())
