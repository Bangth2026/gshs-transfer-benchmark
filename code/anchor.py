"""Label-free prevalence anchoring (post hoc).
Shift every prediction on the logit scale by one constant so that the mean prediction equals a published
prevalence for the target survey. Anchor = survey-weighted prevalence (what GSHS fact sheets report), the same
anchor misstated by -20%/+25%, and, for resurveyed countries, the previous wave's weighted prevalence (a stale
fact sheet). Compared with no update and with intercept recalibration on 200 local labels (temporal targets).
Uses stored seed-averaged predictions; nothing is retrained."""
import numpy as np, pandas as pd, glob
from scipy.optimize import brentq
from scipy import stats
from sklearn.metrics import roc_auc_score
from metrics import ece

lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
ex = lambda z: 1 / (1 + np.exp(-z))
def anchor(p, pi):
    z = lg(p); d = brentq(lambda d: ex(z + d).mean() - pi, -10, 10); return ex(z + d)
def ici(y, p):
    from statsmodels.nonparametric.smoothers_lowess import lowess
    f = lowess(y, p, frac=0.75, it=0, return_sorted=False); return float(np.mean(np.abs(f - p)))
def nb(y, p, t=0.10):
    s = p >= t; n = len(y); return float(((s & (y == 1)).sum() - (s & (y == 0)).sum() * t / (1 - t)) / n)
def wprev(d): return float(np.average(d.y, weights=d.weight)) if d.weight.notna().all() else float(d.y.mean())
def mets(y, p):
    return dict(OE=y.mean() / p.mean(), abslogOE=abs(np.log(y.mean() / p.mean())), ece=ece(y, p), ici=ici(y, p), nb10=nb(y, p), auroc=roc_auc_score(y, p))

df = pd.read_parquet("../harmonised.parquet"); df = df[df.suic_ideation.notna()].copy(); df["y"] = df.suic_ideation.astype(int)
rows = []
MODELS = ["GIST", "XGBoost", "LightGBM", "LogReg"]
for tc in sorted(df.country.unique()):
    te = df[df.country == tc]; y = te.y.to_numpy(); pw = wprev(te)
    D = "results_main" if tc in ("KHM", "VNM") else "results_loco"
    for m in MODELS:
        fs = sorted(glob.glob(f"../{D}/pred_suic_ideation_{tc}_{m}_s[0-4].npy"))
        p = np.mean([np.load(f) for f in fs], 0)
        for sc, pi in [("none", None), ("anchor", pw), ("anchor_x0.8", 0.8 * pw), ("anchor_x1.25", min(1.25 * pw, 0.95))]:
            q = p if pi is None else anchor(p, pi)
            rows.append(dict(setting="LOCO", target=tc, model=m, seeds=len(fs), scenario=sc, anchor=pi, observed=y.mean(), **mets(y, q)))
# temporal targets: stale (previous-wave) anchor vs current anchor
PREV = {"BRN_2019": "BRN_2014", "PHL_2019": "PHL_2015", "THA_2021": "THA_2015"}
for tgt, pv in PREV.items():
    te = df[df.survey == tgt]; y = te.y.to_numpy(); pw = wprev(te); pold = wprev(df[df.survey == pv])
    for m in MODELS:
        fs = sorted(glob.glob(f"../results_temporal/pred_{tgt}_pooled_{m}_s[0-9].npy"))
        if not fs: continue
        p = np.mean([np.load(f) for f in fs], 0); assert len(p) == len(y)
        for sc, pi in [("none", None), ("anchor", pw), ("anchor_prev_wave", pold)]:
            q = p if pi is None else anchor(p, pi)
            rows.append(dict(setting="temporal", target=tgt, model=m, seeds=len(fs), scenario=sc, anchor=pi, observed=y.mean(), **mets(y, q)))
R = pd.DataFrame(rows); R.to_csv("../results_rev/anchor_runs.csv", index=False)
L = R[R.setting == "LOCO"]
S = L.groupby(["model", "scenario"])[["abslogOE", "ece", "ici", "nb10", "auroc"]].mean().round(4); print(S.to_string())
S.to_csv("../results_rev/anchor_summary.csv")
tests = []
for m in MODELS:
    a = L[(L.model == m) & (L.scenario == "none")].set_index("target"); b = L[(L.model == m) & (L.scenario == "anchor")].set_index("target")
    for k in ["ici", "ece", "abslogOE"]:
        d = b[k] - a[k]; tests.append(dict(model=m, metric=k, mean_change=d.mean(), improved=int((d < 0).sum()), p=stats.wilcoxon(d).pvalue))
    d = b.nb10 - a.nb10; tests.append(dict(model=m, metric="nb10", mean_change=d.mean(), improved=int((d > 0).sum()), p=stats.wilcoxon(d).pvalue))
T = pd.DataFrame(tests); T.to_csv("../results_rev/anchor_tests.csv", index=False); print(T.round(4).to_string())
print(L[L.target.isin(["KHM", "VNM", "LAO", "MNG"]) & (L.model.isin(["GIST", "XGBoost"]))][["target", "model", "scenario", "anchor", "observed", "OE", "ece", "ici", "nb10"]].round(3).to_string())
print(R[R.setting == "temporal"][["target", "model", "scenario", "anchor", "observed", "OE", "ece", "ici"]].round(3).to_string())
