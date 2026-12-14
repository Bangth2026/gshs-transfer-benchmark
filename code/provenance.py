"""Missingness provenance experiment (post hoc, reviewer round 2 M1).
Each predictor item gets a 'not fielded' flag (1 when the student's survey did not ask the item;
an item counts as fielded in a survey if any student answered it). A skipped item stays missing with
flag 0, so the nonresponse signal is kept. Training adds two copies of the source data in which whole
modules are hidden at random (p = 0.15 per module and student) and flagged as not fielded, so the model
learns that a not-fielded item carries no risk information. Compared learners (XGBoost, same settings
as robustness2.py):
  XGB          values only (missing = NaN)
  XGB+mask     values only, two copies with item-level masking p = 0.15 (as in Table IV)
  XGB+modmask  values only, two copies with module-level masking (control for the flags)
  XGB+prov     values + not-fielded flags, two copies with module-level masking flagged as not fielded
At test time the target's never-asked items carry flag 1. We also hide items in the target (set
missing and flag 1), as in Table IV, and record AUROC, mean prediction and O:E."""
import argparse, json, time, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import roc_auc_score
import run_loco as R
from harmonize import ITEMS

COND = {"none": [], "worry_sleep": ["worry_sleep"], "lonely": ["lonely"], "lonely+worry_sleep": ["lonely", "worry_sleep"],
        "social": "social", "substance": "substance", "violence": "violence"}

ap = argparse.ArgumentParser(); ap.add_argument("--targets", nargs="+"); ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
ap.add_argument("--models", nargs="+", default=["XGB", "XGB+mask", "XGB+modmask", "XGB+prov"])
ap.add_argument("--out", default="../results_prov"); ap.add_argument("--threads", type=int, default=1)
a = ap.parse_args(); out = Path(a.out); out.mkdir(exist_ok=True)
df = pd.read_parquet("../harmonised.parquet"); df = df[df.suic_ideation.notna()].copy(); df["y"] = df.suic_ideation.astype(int)
feats = R.feature_list("suic_ideation", df); items = [f for f in feats if f in ITEMS]
mods = sorted({ITEMS[f][0] for f in items}); mod_items = {m: [f for f in items if ITEMS[f][0] == m] for m in mods}
fielded = df.groupby("survey")[items].apply(lambda g: g.notna().any())          # survey x item
NF = [f"nf_{f}" for f in items]
nfv = (~fielded.loc[df.survey].to_numpy()).astype(np.float32)
for j, f in enumerate(items): df[NF[j]] = nfv[:, j]
countries = sorted(df.country.unique())

def aug(tr, seed, level):
    rng = np.random.default_rng(5000 + seed); parts = [tr]
    for _ in range(2):
        c = tr.copy()
        if level == "item":
            m = rng.random((len(c), len(items))) < 0.15; c[items] = c[items].mask(m)
        else:
            for mo, its in mod_items.items():
                hide = rng.random(len(c)) < 0.15
                c.loc[hide, its] = np.nan; c.loc[hide, [f"nf_{f}" for f in its]] = 1.0
        parts.append(c)
    return pd.concat(parts, ignore_index=True)

def fit(name, tr, va, seed):
    cols = feats + NF if name == "XGB+prov" else feats
    if name == "XGB+mask": tr = aug(tr, seed, "item")
    elif name in ("XGB+modmask", "XGB+prov"): tr = aug(tr, seed, "module")
    m = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                          min_child_weight=5, early_stopping_rounds=50, eval_metric="logloss", random_state=seed, n_jobs=a.threads)
    m.fit(tr[cols], tr.y, eval_set=[(va[cols], va.y)], verbose=False)
    return lambda d: m.predict_proba(d[cols])[:, 1]

def hide(te, cond):
    te = te.copy(); its = COND[cond]
    its = mod_items.get(its, []) if isinstance(its, str) else its
    if its: te[its] = np.nan; te[[f"nf_{f}" for f in its]] = 1.0
    return te, sum(int(te[f"nf_{f}"].mean() < 1) for f in its) if its else 0

for tc in a.targets:
    te0 = df[df.country == tc]
    for seed in a.seeds:
        trc, vac = R.split_validation([c for c in countries if c != tc], seed)
        tr, va = df[df.country.isin(trc)], df[df.country.isin(vac)]
        for name in a.models:
            f = out / f"prov_{tc}_{name}_s{seed}.json"
            if f.exists(): continue
            t0 = time.time(); pred = fit(name, tr, va, seed); r = dict(test_country=tc, model=name, seed=seed, prev=float(te0.y.mean()))
            for cond in COND:
                te, _ = hide(te0, cond); p = pred(te)
                r[f"auroc_{cond}"] = float(roc_auc_score(te.y, p)); r[f"meanpred_{cond}"] = float(p.mean())
                if cond == "none": np.save(out / f"pred_{tc}_{name}_s{seed}.npy", p)
            r["secs"] = time.time() - t0; json.dump(r, open(f, "w"))
            print(tc, seed, name, f"AUROC={r['auroc_none']:.4f} O:E={r['prev']/r['meanpred_none']:.2f} shift_both={r['meanpred_lonely+worry_sleep']-r['meanpred_none']:+.3f} {r['secs']:.0f}s", flush=True)
