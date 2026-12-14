"""Revision experiments for the primary targets (KHM, VNM), same LOCO splits as run_loco.py.
--task ft    : FT-Transformer baseline (every feature is a token; a missing item gets its own learned
               'missing' level instead of being dropped), no graph, no item dropout.
--task grid  : small hyper-parameter grid for GIST (d in {32,64} x layers in {2,3}, lr in {1e-3,2e-3}),
               selected on the source-validation countries (validation log loss), never on the target.
--task drop  : sensitivity analysis without the two symptom items (lonely, worry_sleep)."""
import argparse, json, time, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd, torch
import run_loco as R
from harmonize import ITEMS
from metrics import all_metrics

_enc = R.encode
def encode_ft(df, feats):
    X, codes, present, levels = _enc(df, feats)
    codes = codes.copy(); lv = list(levels)
    for j in range(len(feats)):
        codes[~present[:, j], j] = levels[j]; lv[j] = levels[j] + 1   # extra 'missing' level
    return X, codes, np.ones_like(present), lv

ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True); ap.add_argument("--targets", nargs="+", default=["KHM", "VNM"])
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4]); ap.add_argument("--models", nargs="+", default=["GIST", "XGBoost", "LogReg"])
ap.add_argument("--out", default="../results_rev/deep"); ap.add_argument("--threads", type=int, default=1)
a = ap.parse_args(); torch.set_num_threads(a.threads); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
df = pd.read_parquet("../harmonised.parquet"); df = df[df.suic_ideation.notna()].copy(); df["y"] = df.suic_ideation.astype(int)
feats = R.feature_list("suic_ideation", df)
if a.task == "drop": feats = [f for f in feats if f not in ("lonely", "worry_sleep")]
modules = [ITEMS[f][0] if f in ITEMS else "demo" for f in feats]; countries = sorted(df.country.unique())
if a.task == "grid":
    jobs = [(f"GIST_d{d}_L{L}_lr{lr}", dict(R.DEFAULTS, d=d, layers=L, lr=lr), "GIST") for d in (32, 64) for L in (2, 3) for lr in (2e-3,)]
elif a.task == "ft":
    jobs = [("FT-Transformer", dict(R.DEFAULTS), "SetTransformer")]
else:
    jobs = [(f"{m}-noSymptoms", dict(R.DEFAULTS), m) for m in a.models]
for tc in a.targets:
    te = df[df.country == tc]
    for seed in a.seeds:
        trc, vac = R.split_validation([c for c in countries if c != tc], seed)
        tr, va = df[df.country.isin(trc)], df[df.country.isin(vac)]
        for name, cfg, base in jobs:
            f = out / f"{tc}_{name}_s{seed}.json"
            if f.exists(): continue
            t0 = time.time(); both = pd.concat([va, te])
            R.encode = encode_ft if a.task == "ft" else _enc
            if base in R.VARIANTS: p = R.train_gist(base, tr, va, both, feats, seed, cfg, modules, lambda s: None)
            else: p = R.train_classical(base, tr, va, both, feats, seed)
            R.encode = _enc
            pv, pt = np.clip(p[:len(va)], 1e-6, 1 - 1e-6), p[len(va):]; yv = va.y.to_numpy()
            met = all_metrics(te.y.to_numpy(), pt, te.weight.to_numpy())
            met.update(target=tc, seed=seed, model=name, val_logloss=float(-np.mean(yv * np.log(pv) + (1 - yv) * np.log(1 - pv))),
                       n_feats=len(feats), secs=time.time() - t0)
            met = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in met.items()}
            json.dump(met, open(f, "w")); np.save(out / f"pred_{tc}_{name}_s{seed}.npy", pt)
            print(tc, seed, name, f"AUROC={met['auroc']:.4f} ECE={met['ece']:.4f} val_ll={met['val_logloss']:.4f} {met['secs']:.0f}s", flush=True)
