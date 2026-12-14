"""FT-Transformer in the 16-country LOCO (post hoc, one seed: seed 0, same split as the other learners' seed 0).
Paired PSU-bootstrap differences against GIST and XGBoost (seed 0), DerSimonian-Laird pooling, TOST at 0.01/0.005,
and calibration (|log O:E|) per learner."""
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.metrics import roc_auc_score
df = pd.read_parquet("../harmonised.parquet"); df = df[df.suic_ideation.notna()].copy(); df["y"] = df.suic_ideation.astype(int)
def boot(y, p1, p2, cl, B=500, seed=1):
    rng = np.random.default_rng(seed); uc = np.unique(cl); g = {c: np.where(cl == c)[0] for c in uc}; out = []
    for _ in range(B):
        idx = np.concatenate([g[c] for c in rng.choice(uc, len(uc))])
        if y[idx].min() == y[idx].max(): continue
        out.append(roc_auc_score(y[idx], p1[idx]) - roc_auc_score(y[idx], p2[idx]))
    return np.std(out, ddof=1)
def dl(d, se):
    w = 1 / se**2; fe = np.sum(w * d) / w.sum(); Q = np.sum(w * (d - fe) ** 2); k = len(d)
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - np.sum(w**2) / w.sum())); ws = 1 / (se**2 + tau2); mu = np.sum(ws * d) / ws.sum(); s = np.sqrt(1 / ws.sum())
    t = stats.t.ppf(0.975, k - 2); r = dict(pooled=mu, se=s, lo95=mu - 1.96 * s, hi95=mu + 1.96 * s, lo90=mu - 1.645 * s, hi90=mu + 1.645 * s,
        pi_lo=mu - t * np.sqrt(tau2 + s**2), pi_hi=mu + t * np.sqrt(tau2 + s**2), I2=max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0, k=k)
    for m in (0.01, 0.005): r[f"p_tost_{m}"] = max(1 - stats.norm.cdf((mu + m) / s), stats.norm.cdf((mu - m) / s))
    return r
D = lambda tc: "results_main" if tc in ("KHM", "VNM") else "results_loco"
rows, cal = [], []
for tc in sorted(df.country.unique()):
    te = df[df.country == tc]; y = te.y.to_numpy(); cl = te.psu.fillna("NA").astype(str).to_numpy()
    P = {"FT-Transformer": np.load(f"../results_ft16/pred_{tc}_FT-Transformer_s0.npy"),
         "GIST": np.load(f"../{D(tc)}/pred_suic_ideation_{tc}_GIST_s0.npy"), "XGBoost": np.load(f"../{D(tc)}/pred_suic_ideation_{tc}_XGBoost_s0.npy")}
    for m, p in P.items(): cal.append(dict(country=tc, model=m, auroc=roc_auc_score(y, p), OE=y.mean() / p.mean()))
    for comp in ["GIST", "XGBoost"]:
        rows.append(dict(country=tc, comparator=comp, diff=roc_auc_score(y, P["FT-Transformer"]) - roc_auc_score(y, P[comp]), se=boot(y, P["FT-Transformer"], P[comp], cl)))
cd = pd.DataFrame(rows); cd.to_csv("../results_rev/ft16_country_diffs.csv", index=False)
meta = pd.DataFrame([dict(dl(g["diff"].to_numpy(), g.se.to_numpy()), comparator=c, n_ahead=int((g["diff"] > 0).sum())) for c, g in cd.groupby("comparator")])
meta.to_csv("../results_rev/ft16_meta.csv", index=False); print(meta.round(4).to_string())
C = pd.DataFrame(cal); C["abslogOE"] = np.abs(np.log(C.OE)); C.to_csv("../results_rev/ft16_calibration.csv", index=False)
print(C.groupby("model")[["auroc", "abslogOE"]].mean().round(4)); W = C.pivot(index="country", columns="model", values="abslogOE")
for m in ["GIST", "XGBoost"]:
    d = W["FT-Transformer"] - W[m]; print(f"|logOE| FT - {m}: mean {d.mean():+.4f}, FT better in {(d < 0).sum()}/16, Wilcoxon p={stats.wilcoxon(d).pvalue:.3f}")
