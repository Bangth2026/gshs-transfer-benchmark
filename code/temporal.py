"""Temporal (+geographic) validation on the three countries with two GSHS waves.
Targets: Brunei 2019, Philippines 2019, Thailand 2021. Training data are restricted to surveys fielded
up to 2016, so every test survey is 3-6 years later than anything seen in training and uses the revised
2019+ questionnaire (e.g. Philippines 2019 has no tobacco module).
Designs:  pooled  = all surveys <=2016, including the target country's earlier wave
          nohist  = all surveys <=2016 except the target country's earlier wave (geographic + temporal)
          ownwave = the target country's earlier wave only (80/20 split for early stopping)
"""
import argparse, json, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd, torch
import run_loco as R
from harmonize import ITEMS
from metrics import all_metrics

TARGETS = {"BRN_2019": "BRN_2014", "PHL_2019": "PHL_2015", "THA_2021": "THA_2015"}

def augment_mask(tr, feats, seed, copies=2, p=0.15):
    rng = np.random.default_rng(5000 + seed); items = [f for f in feats if f in ITEMS]; parts = [tr]
    for _ in range(copies):
        c = tr.copy(); c[items] = c[items].mask(rng.random((len(c), len(items))) < p); parts.append(c)
    return pd.concat(parts, ignore_index=True)

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--targets", nargs="+", default=list(TARGETS))
ap.add_argument("--designs", nargs="+", default=["pooled", "nohist"]); ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
ap.add_argument("--models", nargs="+", default=["LogReg", "XGBoost", "XGBoost+mask", "LightGBM", "SetTransformer", "GIST"])
ap.add_argument("--out", default="results_temporal"); ap.add_argument("--threads", type=int, default=2)
a = ap.parse_args(); torch.set_num_threads(a.threads); out = Path(a.out); out.mkdir(exist_ok=True)
df = pd.read_parquet(a.data); df = df[df.suic_ideation.notna()].copy(); df["y"] = df.suic_ideation.astype(int)
feats = R.feature_list("suic_ideation", df); modules = [ITEMS[f][0] if f in ITEMS else "demo" for f in feats]
cfg = dict(R.DEFAULTS); log = lambda s: None
early = df[df.year <= 2016]
for tgt in a.targets:
    te = df[df.survey == tgt]; prev_wave = TARGETS[tgt]; tc = tgt[:3]
    for design in a.designs:
        for seed in a.seeds:
            if design == "ownwave":
                own = df[df.survey == prev_wave]; rng = np.random.default_rng(seed); msk = rng.random(len(own)) < 0.8
                tr, va = own[msk], own[~msk]
            else:
                pool = early if design == "pooled" else early[early.country != tc]
                cands = sorted(c for c in pool.country.unique() if c != tc)
                vac = list(np.random.default_rng(seed).choice(cands, 2, replace=False))
                tr, va = pool[~pool.country.isin(vac)], pool[pool.country.isin(vac)]
            for m in a.models:
                f = out / f"tmp_{tgt}_{design}_{m}_s{seed}.json"
                if f.exists(): continue
                t0 = time.time()
                if m in R.VARIANTS: p = R.train_gist(m, tr, va, te, feats, seed, cfg, modules, log)
                elif m.endswith("+mask"): p = R.train_classical(m[:-5], augment_mask(tr, feats, seed), va, te, feats, seed)
                else: p = R.train_classical(m, tr, va, te, feats, seed)
                y = te.y.to_numpy(); met = all_metrics(y, p, te.weight.to_numpy())
                met.update(target=tgt, design=design, model=m, seed=seed, n_train=len(tr), mean_pred=float(p.mean()), prev=float(y.mean()), secs=time.time() - t0)
                met = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in met.items()}
                json.dump(met, open(f, "w")); np.save(out / f"pred_{tgt}_{design}_{m}_s{seed}.npy", p)
                print(tgt, design, seed, m, f"AUROC={met['auroc']:.4f} ECE={met['ece']:.4f} pred={met['mean_pred']:.3f} prev={met['prev']:.3f} {met['secs']:.0f}s", flush=True)
