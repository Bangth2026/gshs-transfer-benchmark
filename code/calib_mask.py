"""Does training-time masking change calibration in the held-out country?  Mechanism test for the
Viet Nam calibration gap: in the source surveys, students who skip an item report more ideation
(results_rev/nonresponse_risk.csv), so learners that read 'missing' as informative raise their
predictions when an item was never fielded.  Masked copies of the source data teach 'missing is
uninformative'.  LOCO over all 16 countries, 5 seeds, same validation splits as run_loco.py."""
import json, sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, statsmodels.api as sm
import run_loco as R
from harmonize import ITEMS
from metrics import ece
from sklearn.metrics import roc_auc_score
import xgboost as xgb
from sklearn.linear_model import LogisticRegression

def augment_mask(tr, feats, seed, copies=2, p=0.15):
    rng = np.random.default_rng(5000 + seed); items = [f for f in feats if f in ITEMS]; parts = [tr]
    for _ in range(copies):
        c = tr.copy(); m = rng.random((len(c), len(items))) < p; c[items] = c[items].mask(m); parts.append(c)
    return pd.concat(parts, ignore_index=True)

def fit(name, tr, va, feats, seed):
    if name.endswith("+mask"): name = name[:-5]; tr = augment_mask(tr, feats, seed)
    if name == "XGBoost":
        m = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                              min_child_weight=5, early_stopping_rounds=50, eval_metric="logloss", random_state=seed, n_jobs=2)
        m.fit(tr[feats], tr.y, eval_set=[(va[feats], va.y)], verbose=False); return lambda d: m.predict_proba(d[feats])[:, 1]
    Xtr, mu = R.tab_matrix(tr, feats); best = None
    for C in (0.01, 0.1, 1.0):
        lr = LogisticRegression(C=C, max_iter=2000).fit(Xtr, tr.y)
        pv = lr.predict_proba(R.tab_matrix(va, feats, mu)[0])[:, 1].clip(1e-6, 1 - 1e-6); yv = va.y.to_numpy()
        ll = -np.mean(yv * np.log(pv) + (1 - yv) * np.log(1 - pv))
        if best is None or ll < best[0]: best = (ll, lr)
    return lambda d: best[1].predict_proba(R.tab_matrix(d, feats, mu)[0])[:, 1]

lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
df = pd.read_parquet("../harmonised.parquet"); df = df[df.suic_ideation.notna()].copy(); df["y"] = df.suic_ideation.astype(int)
feats = R.feature_list("suic_ideation", df); countries = sorted(df.country.unique())
targets = sys.argv[1:] or countries; rows = []
for tc in targets:
    te = df[df.country == tc]; y = te.y.to_numpy(); P = {}
    for seed in range(5):
        trc, vac = R.split_validation([c for c in countries if c != tc], seed)
        tr, va = df[df.country.isin(trc)], df[df.country.isin(vac)]
        for m in ("XGBoost", "XGBoost+mask", "LogReg", "LogReg+mask"):
            P.setdefault(m, []).append(fit(m, tr, va, feats, seed)(te))
    for m, ps in P.items():
        p = np.mean(ps, 0)
        citl = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lg(p)).fit().params[0]
        rows.append(dict(target=tc, model=m, auroc=roc_auc_score(y, p), prev=y.mean(), mean_pred=p.mean(), OE=y.mean() / p.mean(), citl=citl, ece=ece(y, p)))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(f"../results_rev/calib_mask_{'_'.join(targets) if len(targets) < 3 else 'all'}.csv", index=False)
