"""Secondary analysis (pre-specified before its results were seen): robustness to questionnaire
heterogeneity. Models are trained once per (target country, seed) exactly as in run_loco.py; at test
time whole questionnaire modules are hidden from the target country's inputs (set to missing),
mimicking a country that did not field those items (Cambodia 2013, for instance, lacks the six
social/protective items). We report AUROC under each masking condition.
"""
import argparse, json, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score

import run_loco as R
from harmonize import ITEMS
from models import GIST, build_item_graph

CONDITIONS = {"none": [], "social": ["social"], "substance": ["substance"], "violence": ["violence"],
              "hygiene": ["hygiene"], "social+substance": ["social", "substance"],
              "random50": "random50", "worry_sleep": ["@worry_sleep"], "lonely": ["@lonely"],
              "lonely+worry_sleep": ["@lonely", "@worry_sleep"]}


def masked(te, feats, cond, seed):
    te = te.copy()
    if cond == "random50":
        rng = np.random.default_rng(1000 + seed)
        items = [f for f in feats if f in ITEMS]
        drop = list(rng.choice(items, size=len(items) // 2, replace=False))
    elif CONDITIONS[cond] and str(CONDITIONS[cond][0]).startswith("@"):
        drop = [c[1:] for c in CONDITIONS[cond]]
    else:
        drop = [f for f in feats if f in ITEMS and ITEMS[f][0] in CONDITIONS[cond]]
    te[drop] = np.nan
    return te


def gist_model(variant, tr, va, feats, seed, cfg, modules):
    """Same training loop as run_loco.train_gist but returns a predictor."""
    use_gcn, use_bias, use_drop, use_adv = R.VARIANTS[variant]
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    Xtr, ctr, ptr, levels = R.encode(tr, feats); _, cva, pva, _ = R.encode(va, feats)
    A = build_item_graph(Xtr, modules, k=cfg["graph_k"]) if (use_gcn or use_bias) else None
    model = GIST(len(feats), levels, A, d=cfg["d"], layers=cfg["layers"], heads=cfg["heads"], dropout=cfg["dropout"],
                 use_gcn=use_gcn, use_attn_bias=use_bias)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    ytr = torch.tensor(tr.y.to_numpy(), dtype=torch.float32); ct, pt = torch.tensor(ctr), torch.tensor(ptr)

    def predict(c, p):
        model.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(c), 4096):
                out.append(torch.sigmoid(model(torch.tensor(c[i:i+4096]), torch.tensor(p[i:i+4096]))[0]).numpy())
        return np.concatenate(out)
    best, state, wait = np.inf, None, 0; yv = va.y.to_numpy()
    for ep in range(cfg["max_epochs"]):
        model.train()
        for b in R._batches(len(ytr), cfg["batch"], rng):
            pres = pt[b].clone()
            if use_drop: pres = pres & (torch.rand(pres.shape) > cfg["item_drop"])
            loss = F.binary_cross_entropy_with_logits(model(ct[b], pres)[0], ytr[b]); opt.zero_grad(); loss.backward(); opt.step()
        pv = np.clip(predict(cva, pva), 1e-6, 1-1e-6); vl = -np.mean(yv*np.log(pv)+(1-yv)*np.log(1-pv))
        if vl < best - 1e-4: best, wait, state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg["patience"]: break
    model.load_state_dict(state)
    return lambda df: predict(*[R.encode(df, feats)[i] for i in (1, 2)])


def augment_mask(tr, feats, seed, copies=2, p=0.15):
    """Item-dropout analogue for tabular learners: append copies of the training data in which each
    observed item is set to missing with probability p (same rate as GIST's item dropout)."""
    rng = np.random.default_rng(5000 + seed); items = [f for f in feats if f in ITEMS]; parts = [tr]
    for _ in range(copies):
        c = tr.copy(); m = rng.random((len(c), len(items))) < p
        c[items] = c[items].mask(m); parts.append(c)
    return pd.concat(parts, ignore_index=True)


def tree_model(name, tr, va, feats, seed):
    if name.endswith("+mask"):
        name = name[:-5]; tr = augment_mask(tr, feats, seed)
    if name == "XGBoost":
        import xgboost as xgb
        m = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                              min_child_weight=5, early_stopping_rounds=50, eval_metric="logloss", random_state=seed, n_jobs=2)
        m.fit(tr[feats], tr.y, eval_set=[(va[feats], va.y)], verbose=False)
        return lambda df: m.predict_proba(df[feats])[:, 1]
    if name == "LogReg":
        from sklearn.linear_model import LogisticRegression
        Xtr, mu = R.tab_matrix(tr, feats); best = None
        for C in (0.01, 0.1, 1.0):
            lr = LogisticRegression(C=C, max_iter=2000).fit(Xtr, tr.y)
            pv = lr.predict_proba(R.tab_matrix(va, feats, mu)[0])[:, 1].clip(1e-6, 1-1e-6); yv = va.y.to_numpy()
            ll = -np.mean(yv*np.log(pv)+(1-yv)*np.log(1-pv))
            if best is None or ll < best[0]: best = (ll, lr)
        return lambda df: best[1].predict_proba(R.tab_matrix(df, feats, mu)[0])[:, 1]


ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--target", default="suic_ideation")
ap.add_argument("--test-countries", nargs="+"); ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
ap.add_argument("--models", nargs="+", default=["LogReg", "XGBoost", "GIST", "GIST-noDrop"])
ap.add_argument("--out", default="results_robust"); ap.add_argument("--threads", type=int, default=2)
a = ap.parse_args(); torch.set_num_threads(a.threads)
out = Path(a.out); out.mkdir(exist_ok=True)
df = pd.read_parquet(a.data); df = df[df[a.target].notna()].copy(); df["y"] = df[a.target].astype(int)
feats = R.feature_list(a.target, df); modules = [ITEMS[f][0] if f in ITEMS else "demo" for f in feats]
cfg = dict(R.DEFAULTS); countries = sorted(df.country.unique())
for tc in a.test_countries:
    te0 = df[df.country == tc]
    for seed in a.seeds:
        trc, vac = R.split_validation([c for c in countries if c != tc], seed)
        tr, va = df[df.country.isin(trc)], df[df.country.isin(vac)]
        for m in a.models:
            f = out / f"rob_{a.target}_{tc}_{m}_s{seed}.json"
            if f.exists(): continue
            t0 = time.time()
            pred = gist_model(m, tr, va, feats, seed, cfg, modules) if m in R.VARIANTS else tree_model(m, tr, va, feats, seed)
            res = {"test_country": tc, "model": m, "seed": seed, "prev": float(te0.y.mean())}
            for cond in CONDITIONS:
                te = masked(te0, feats, cond, seed); p = pred(te)
                res[f"auroc_{cond}"] = float(roc_auc_score(te.y, p)); res[f"auprc_{cond}"] = float(average_precision_score(te.y, p))
                res[f"meanpred_{cond}"] = float(p.mean()); res[f"nmasked_{cond}"] = int(sum(te0[c].notna().any() and te[c].isna().all() for c in feats))
            json.dump(res, open(f, "w")); print(tc, seed, m, {k: round(v, 4) for k, v in res.items() if k.startswith("auroc")}, f"{time.time()-t0:.0f}s", flush=True)
