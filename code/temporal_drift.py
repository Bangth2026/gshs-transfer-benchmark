"""Does transferred discrimination decay over time? Train without the target country (surveys <=2016),
then score both waves of the target country: earlier wave (geographic transfer only) and later wave
(geographic + 3-6 years). Classical learners, 3 seeds, seed-averaged predictions."""
import json, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import run_loco as R
from metrics import cluster_bootstrap, ece
TARGETS = {"BRN_2019": "BRN_2014", "PHL_2019": "PHL_2015", "THA_2021": "THA_2015"}
df = pd.read_parquet("../harmonised.parquet"); df = df[df.suic_ideation.notna()].copy(); df["y"] = df.suic_ideation.astype(int)
feats = R.feature_list("suic_ideation", df); early = df[df.year <= 2016]; rows = []
for tgt, old in TARGETS.items():
    tc = tgt[:3]; pool = early[early.country != tc]
    for m in ["LogReg", "XGBoost", "LightGBM"]:
        P = {old: [], tgt: []}
        for seed in [0, 1, 2]:
            cands = sorted(c for c in pool.country.unique()); vac = list(np.random.default_rng(seed).choice(cands, 2, replace=False))
            tr, va = pool[~pool.country.isin(vac)], pool[pool.country.isin(vac)]
            for s in P:
                P[s].append(R.train_classical(m, tr, va, df[df.survey == s], feats, seed))
        for s in P:
            te = df[df.survey == s]; y = te.y.to_numpy(); p = np.mean(P[s], 0)
            lo, hi = cluster_bootstrap(y, p, te.psu.fillna("NA").astype(str).to_numpy(), B=500, seed=0)
            rows.append(dict(target=tgt, wave=s, model=m, auroc=roc_auc_score(y, p), lo=lo, hi=hi, ece=ece(y, p), prev=y.mean(), mean_pred=p.mean()))
            print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("../results_temporal_summary_drift.csv", index=False)
