"""Revision analyses computed from saved predictions (no retraining):
(1) per-country paired PSU-bootstrap AUROC differences, DerSimonian-Laird random-effects pooling with
    prediction interval and I^2, and equivalence (TOST) against margins 0.01 and 0.02;
(2) extended calibration for the primary targets: slope, calibration-in-the-large (CITL), O:E, ICI,
    scaled Brier; (3) sensitivity/specificity/PPV/NPV/net benefit at fixed thresholds;
(4) stratified PSU bootstrap (PSUs resampled within strata) as a sensitivity analysis for the CIs;
(5) Holm correction for the temporal-validation contrasts."""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
import statsmodels.api as sm
sys.path.insert(0, str(Path(__file__).parent))
from metrics import ece

OUT = Path("../results_rev"); OUT.mkdir(exist_ok=True)
df = pd.read_parquet("../harmonised.parquet"); df = df[df.suic_ideation.notna()].copy(); df["y"] = df.suic_ideation.astype(int)
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))

def seedavg(folder, tc, m):
    fs = sorted(glob.glob(f"{folder}/pred_suic_ideation_{tc}_{m}_s[0-9].npy")) or sorted(glob.glob(f"../results_main/pred_suic_ideation_{tc}_{m}_s[0-9].npy"))
    assert fs, (folder, tc, m)
    return np.mean([np.load(f) for f in fs], 0), len(fs)

def boot_diff(y, p1, p2, cl, B=1000, seed=0, strata=None):
    rng = np.random.default_rng(seed); uc = np.unique(cl); groups = {c: np.where(cl == c)[0] for c in uc}
    if strata is not None:
        st = pd.Series(strata).groupby(cl).first(); by = {s: st.index[st == s].to_numpy() for s in st.unique()}
    out = []
    for _ in range(B):
        if strata is None:
            take = rng.choice(uc, len(uc))
        else:
            take = np.concatenate([rng.choice(v, len(v)) for v in by.values()])
        idx = np.concatenate([groups[c] for c in take])
        if y[idx].min() == y[idx].max(): continue
        out.append(roc_auc_score(y[idx], p1[idx]) - roc_auc_score(y[idx], p2[idx]))
    return np.array(out)

# ---------------------------------------------------------------- (1) meta-analysis across 16 LOCO targets
rows = []
for tc in sorted(df.country.unique()):
    te = df[df.country == tc]; y = te.y.to_numpy(); cl = te.psu.fillna("NA").astype(str).to_numpy()
    pg, _ = seedavg("../results_loco", tc, "GIST")
    for comp in ["XGBoost", "LightGBM", "LogReg", "SetTransformer"]:
        pc, _ = seedavg("../results_loco", tc, comp)
        b = boot_diff(y, pg, pc, cl, B=500, seed=1)
        rows.append(dict(country=tc, comparator=comp, auroc_gist=roc_auc_score(y, pg), auroc_comp=roc_auc_score(y, pc),
                         diff=roc_auc_score(y, pg) - roc_auc_score(y, pc), se=b.std(ddof=1)))
cd = pd.DataFrame(rows); cd.to_csv(OUT / "country_diffs.csv", index=False)

def dl(d, se):
    w = 1 / se**2; fe = np.sum(w * d) / w.sum(); Q = np.sum(w * (d - fe) ** 2); k = len(d)
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - np.sum(w**2) / w.sum()))
    ws = 1 / (se**2 + tau2); mu = np.sum(ws * d) / ws.sum(); semu = np.sqrt(1 / ws.sum())
    I2 = max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0
    t = stats.t.ppf(0.975, k - 2); pi = (mu - t * np.sqrt(tau2 + semu**2), mu + t * np.sqrt(tau2 + semu**2))
    z90 = stats.norm.ppf(0.95)
    return dict(pooled=mu, se=semu, lo95=mu - 1.96 * semu, hi95=mu + 1.96 * semu, lo90=mu - z90 * semu, hi90=mu + z90 * semu,
                p=2 * (1 - stats.norm.cdf(abs(mu / semu))), tau2=tau2, I2=I2, pi_lo=pi[0], pi_hi=pi[1], k=k)
meta = []
for comp, g in cd.groupby("comparator"):
    r = dl(g["diff"].to_numpy(), g.se.to_numpy()); r["comparator"] = comp
    for m in (0.01, 0.02):  # TOST: equivalent if 90% CI inside (-m, m)
        r[f"equiv_{m}"] = bool(r["lo90"] > -m and r["hi90"] < m)
        r[f"p_tost_{m}"] = max(1 - stats.norm.cdf((r["pooled"] + m) / r["se"]), stats.norm.cdf((r["pooled"] - m) / r["se"]))
    r["n_ahead"] = int((g["diff"] > 0).sum()); r["n_behind"] = int((g["diff"] < 0).sum())
    meta.append(r)
meta = pd.DataFrame(meta); meta.to_csv(OUT / "meta_analysis.csv", index=False); print(meta.round(4).to_string())

# ---------------------------------------------------------------- (2)(3)(4) primary targets
MODELS = ["GIST", "SetTransformer", "XGBoost", "LightGBM", "LogReg", "RandomForest", "MLP"]
cal, thr, sb = [], [], []
for tc in ["KHM", "VNM"]:
    te = df[df.country == tc]; y = te.y.to_numpy(); cl = te.psu.fillna("NA").astype(str).to_numpy(); stt = te.stratum.astype(str).to_numpy()
    P = {m: seedavg("../results_main", tc, m)[0] for m in MODELS}
    for m, p in P.items():
        X = sm.add_constant(lg(p)); slope = sm.GLM(y, X, family=sm.families.Binomial()).fit().params[1]
        citl = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lg(p)).fit().params[0]
        sm_ = sm.nonparametric.lowess(y, p, frac=0.75, it=0, return_sorted=False); ici = np.mean(np.abs(sm_ - p))
        brier = np.mean((p - y) ** 2); prev = y.mean()
        cal.append(dict(target=tc, model=m, auroc=roc_auc_score(y, p), prev=prev, mean_pred=p.mean(), OE=y.sum() / p.sum(),
                        citl=citl, slope=slope, ece=ece(y, p), ici=ici, brier=brier, scaled_brier=1 - brier / (prev * (1 - prev))))
        for t in (0.05, 0.10, 0.15, 0.20, 0.30):
            f = p >= t; tp = (f & (y == 1)).sum(); fp = (f & (y == 0)).sum(); n = len(y)
            thr.append(dict(target=tc, model=m, threshold=t, flagged=f.mean(), sens=tp / y.sum(), spec=((~f) & (y == 0)).sum() / (y == 0).sum(),
                            ppv=tp / max(f.sum(), 1), npv=((~f) & (y == 0)).sum() / max((~f).sum(), 1),
                            net_benefit=tp / n - fp / n * t / (1 - t), nb_treat_all=prev - (1 - prev) * t / (1 - t)))
    for comp in ["XGBoost", "LightGBM", "LogReg"]:
        for kind, s in (("PSU", None), ("PSU within strata", stt)):
            b = boot_diff(y, P["GIST"], P[comp], cl, B=1000, seed=2, strata=s)
            sb.append(dict(target=tc, comparator=comp, bootstrap=kind, diff=roc_auc_score(y, P["GIST"]) - roc_auc_score(y, P[comp]),
                           lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5), n_psu=len(np.unique(cl)), n_strata=len(np.unique(stt))))
pd.DataFrame(cal).to_csv(OUT / "calibration_primary.csv", index=False); print(pd.DataFrame(cal).round(3).to_string())
pd.DataFrame(thr).to_csv(OUT / "thresholds_primary.csv", index=False)
pd.DataFrame(sb).to_csv(OUT / "stratified_bootstrap.csv", index=False); print(pd.DataFrame(sb).round(4).to_string())

# ---------------------------------------------------------------- (5) Holm for temporal contrasts
tc_ = pd.read_csv("/mnt/project-files/q1-hybrid-transformer/results/temporal_contrasts.csv")
order = np.argsort(tc_.p.to_numpy()); m = len(tc_); adj = np.empty(m); run = 0
for r, i in enumerate(order):
    run = max(run, min(1, (m - r) * tc_.p.iloc[i])); adj[i] = run
tc_["p_holm"] = adj; tc_.to_csv(OUT / "temporal_contrasts_holm.csv", index=False)
print(tc_[tc_.p_holm < 0.05].round(4).to_string())
