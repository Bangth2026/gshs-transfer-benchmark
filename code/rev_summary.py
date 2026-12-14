"""Aggregate the revision experiments into CSVs used by the manuscript and supplement."""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).parent))
from metrics import ece, cluster_bootstrap, paired_cluster_bootstrap_diff

O = Path("../results_rev"); df = pd.read_parquet("../harmonised.parquet"); df = df[df.suic_ideation.notna()]
Y = {tc: (df[df.country == tc].suic_ideation.astype(int).to_numpy(), df[df.country == tc].psu.fillna("NA").astype(str).to_numpy()) for tc in ["KHM", "VNM"]}
def avg(fs): return np.mean([np.load(f) for f in fs], 0)
def main_pred(tc, m): return avg(sorted(glob.glob(f"../results_main/pred_suic_ideation_{tc}_{m}_s[0-4].npy")))

# --- ablation, 5 seeds
rows = []
for tc in ["KHM", "VNM"]:
    y, cl = Y[tc]
    for m in ["GIST", "GIST-noGCN", "GIST-noBias", "GIST-noDrop", "GIST+adv", "SetTransformer"]:
        fs = sorted(glob.glob(f"../results_main/pred_suic_ideation_{tc}_{m}_s*.npy")) + sorted(glob.glob(f"../results_abl5_{tc}/pred_suic_ideation_{tc}_{m}_s*.npy"))
        per = [roc_auc_score(y, np.load(f)) for f in fs]; pe = [ece(y, np.load(f)) for f in fs]; p = avg(fs)
        r = dict(target=tc, model=m, seeds=len(fs), auroc_mean=np.mean(per), auroc_sd=np.std(per, ddof=1), ece_mean=np.mean(pe), auroc_avgpred=roc_auc_score(y, p), ece_avgpred=ece(y, p))
        if m != "GIST" and len(fs) == 5:
            d, lo, hi, pv = paired_cluster_bootstrap_diff(y, p, main_pred(tc, "GIST"), cl, B=1000, seed=3); r.update(diff_vs_gist=d, lo=lo, hi=hi, p=pv)
        rows.append(r)
pd.DataFrame(rows).to_csv(O / "ablation5.csv", index=False); print(pd.DataFrame(rows).round(4).to_string())

# --- FT-Transformer, grid, no-symptom sensitivity
J = pd.DataFrame([json.load(open(f)) for f in glob.glob("../results_rev/deep/*.json")])
if len(J):
    J.to_csv(O / "deep_runs.csv", index=False)
    print(J.groupby(["target", "model"]).agg(n=("auroc", "size"), auroc=("auroc", "mean"), ece=("ece", "mean"), val_ll=("val_logloss", "mean")).round(4).to_string())
    out = []
    for (tc, m), g in J.groupby(["target", "model"]):
        if len(g) < 3: continue
        y, cl = Y[tc]; p = avg([f"../results_rev/deep/pred_{tc}_{m}_s{s}.npy" for s in sorted(g.seed.astype(int))])
        lo, hi = cluster_bootstrap(y, p, cl, B=1000, seed=0)
        base = m.replace("-noSymptoms", "") if m.endswith("-noSymptoms") else "GIST"
        pb = main_pred(tc, base) if base != "FT-Transformer" else None
        d = paired_cluster_bootstrap_diff(y, p, pb, cl, B=1000, seed=4) if pb is not None else (np.nan,) * 4
        out.append(dict(target=tc, model=m, seeds=len(g), auroc=roc_auc_score(y, p), lo=lo, hi=hi, ece=ece(y, p), mean_pred=p.mean(),
                        prev=y.mean(), ref=base, diff_vs_ref=d[0], diff_lo=d[1], diff_hi=d[2], diff_p=d[3]))
    pd.DataFrame(out).to_csv(O / "deep_summary.csv", index=False); print(pd.DataFrame(out).round(4).to_string())

# --- masking in 16 countries incl. GIST, and single-item hiding (worry_sleep, lonely)
R16 = pd.DataFrame([json.load(open(f)) for f in glob.glob("../results_rob16v2/*.json")])
if len(R16):
    R16.to_csv(O / "rob16v2_runs.csv", index=False)
    conds = ["social", "substance", "violence", "hygiene", "social+substance", "random50", "worry_sleep", "lonely", "lonely+worry_sleep"]
    for c in conds:
        R16[f"d_{c}"] = R16[f"auroc_{c}"] - R16.auroc_none; R16[f"shift_{c}"] = R16[f"meanpred_{c}"] - R16.meanpred_none
    C = R16[R16.model.isin(["GIST", "XGBoost", "XGBoost+mask"])].groupby(["test_country", "model"]).mean(numeric_only=True).reset_index()
    nseed = R16[R16.model == "GIST"].groupby("test_country").seed.nunique()
    print("seeds per country (GIST):", nseed.to_dict())
    piv = C.groupby("model")[[f"d_{c}" for c in conds] + [f"shift_{c}" for c in conds] + ["auroc_none"]].mean().T
    print(piv.round(4).to_string()); piv.to_csv(O / "rob16v2_summary.csv")
    from scipy.stats import wilcoxon
    res = []
    for c in conds:
        D = C.pivot(index="test_country", columns="model", values=f"d_{c}").dropna(); S = C.pivot(index="test_country", columns="model", values=f"shift_{c}").dropna()
        res.append(dict(condition=c, n=len(D), gist=D.GIST.mean(), xgb=D.XGBoost.mean(), xgbm=D["XGBoost+mask"].mean(),
                        gist_less_loss=int((D.GIST > D.XGBoost).sum()), p=wilcoxon(D.GIST, D.XGBoost).pvalue,
                        xgbm_less_loss=int((D["XGBoost+mask"] > D.XGBoost).sum()), p_mask=wilcoxon(D["XGBoost+mask"], D.XGBoost).pvalue,
                        shift_gist=S.GIST.mean(), shift_xgb=S.XGBoost.mean(), shift_xgbm=S["XGBoost+mask"].mean(),
                        xgb_up=int((S.XGBoost > S.GIST).sum()), p_shift=wilcoxon(S.XGBoost, S.GIST).pvalue))
    pd.DataFrame(res).to_csv(O / "rob16v2_tests.csv", index=False); print(pd.DataFrame(res).round(4).to_string())
J = pd.DataFrame([json.load(open(f)) for f in glob.glob("../results_rev/deep/*.json")])
if len(J):
    J.to_csv(O / "deep_runs.csv", index=False)
    print(J.groupby(["target", "model"]).agg(n=("auroc", "size"), auroc=("auroc", "mean"), ece=("ece", "mean"), val_ll=("val_logloss", "mean")).round(4).to_string())
    out = []
    for (tc, m), g in J.groupby(["target", "model"]):
        if len(g) < 3: continue
        y, cl = Y[tc]; p = avg([f"../results_rev/deep/pred_{tc}_{m}_s{s}.npy" for s in sorted(g.seed.astype(int))])
        lo, hi = cluster_bootstrap(y, p, cl, B=1000, seed=0)
        base = m.replace("-noSymptoms", "") if m.endswith("-noSymptoms") else "GIST"
        pb = main_pred(tc, base) if base != "FT-Transformer" else None
        d = paired_cluster_bootstrap_diff(y, p, pb, cl, B=1000, seed=4) if pb is not None else (np.nan,) * 4
        out.append(dict(target=tc, model=m, seeds=len(g), auroc=roc_auc_score(y, p), lo=lo, hi=hi, ece=ece(y, p), mean_pred=p.mean(),
                        prev=y.mean(), ref=base, diff_vs_ref=d[0], diff_lo=d[1], diff_hi=d[2], diff_p=d[3]))
    pd.DataFrame(out).to_csv(O / "deep_summary.csv", index=False); print(pd.DataFrame(out).round(4).to_string())

