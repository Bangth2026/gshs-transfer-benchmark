"""Extended calibration and paired PSU-bootstrap difference vs GIST for FT-Transformer (primary targets)."""
import glob, numpy as np, pandas as pd, statsmodels.api as sm
from sklearn.metrics import roc_auc_score, average_precision_score
from metrics import ece
df = pd.read_parquet("../harmonised.parquet"); df = df[df.suic_ideation.notna()]
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1)); rows = []
for tc in ["KHM", "VNM"]:
    te = df[df.country == tc]; y = te.suic_ideation.astype(int).to_numpy(); cl = te.psu.fillna("NA").astype(str).to_numpy()
    fs = sorted(glob.glob(f"../results_rev/deep/pred_{tc}_FT-Transformer_s[0-9].npy")); p = np.mean([np.load(f) for f in fs], 0)
    g = np.mean([np.load(f) for f in glob.glob(f"../results_main/pred_suic_ideation_{tc}_GIST_s[0-9].npy")], 0)
    slope = sm.GLM(y, sm.add_constant(lg(p)), family=sm.families.Binomial()).fit().params[1]
    citl = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lg(p)).fit().params[0]
    ici = np.mean(np.abs(sm.nonparametric.lowess(y, p, frac=0.75, it=0, return_sorted=False) - p))
    brier = np.mean((p - y) ** 2); prev = y.mean()
    rng = np.random.default_rng(0); uc = np.unique(cl); grp = {c: np.where(cl == c)[0] for c in uc}; A, Dd = [], []
    for b in range(2000):
        s = np.concatenate([grp[c] for c in rng.choice(uc, len(uc))])
        if y[s].min() == y[s].max(): continue
        a1 = roc_auc_score(y[s], p[s]); A.append(a1); Dd.append(a1 - roc_auc_score(y[s], g[s]))
    A, Dd = np.array(A), np.array(Dd)
    rows.append(dict(target=tc, seeds=len(fs), auroc=roc_auc_score(y, p), lo=np.quantile(A, .025), hi=np.quantile(A, .975),
                     diff=roc_auc_score(y, p) - roc_auc_score(y, g), dlo=np.quantile(Dd, .025), dhi=np.quantile(Dd, .975), dp=2 * min((Dd <= 0).mean(), (Dd >= 0).mean()),
                     auprc=average_precision_score(y, p), mean_pred=p.mean(), OE=y.sum() / p.sum(), citl=citl, slope=slope, ici=ici, ece=ece(y, p),
                     scaled_brier=1 - brier / (prev * (1 - prev))))
r = pd.DataFrame(rows); r.to_csv("../results_rev/ft_calibration.csv", index=False); print(r.round(4).to_string())
