"""Leave-one-country-out (LOCO) experiments on harmonised GSHS data.
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

Usage
  python run_loco.py --data harmonised.parquet --target suic_ideation \
      --test-countries KHM VNM --seeds 0 1 2 3 4 --out results/
The harmonised table is produced by prepare_data.py from the WHO public-use
files. All hyper-parameters are fixed in advance (see DEFAULTS) or chosen on
held-out *source* countries; the target country is never used for tuning.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from harmonize import ITEMS, LEAKY
from metrics import all_metrics, cluster_bootstrap
from models import GIST, MLP, build_item_graph

DEFAULTS = dict(d=32, layers=2, heads=4, dropout=0.1, lr=2e-3, wd=1e-4, batch=1024,
                max_epochs=12, patience=3, item_drop=0.15, adv_lambda=0.1, graph_k=5)
VARIANTS = {
    # name: (use_gcn, use_attn_bias, item_drop, adversarial)
    "GIST":            (True, True, True, False),
    "GIST+adv":        (True, True, True, True),
    "GIST-noGCN":      (False, True, True, False),
    "GIST-noBias":     (True, False, True, False),
    "GIST-noDrop":     (True, True, False, False),
    "SetTransformer":  (False, False, False, False),  # FT-Transformer-style tokens, no graph, no item dropout
}


def feature_list(target: str, df: pd.DataFrame) -> list[str]:
    drop = {target, *LEAKY[target]}
    feats = [c for c in ITEMS if c not in drop] + ["age", "female"]
    return [c for c in feats if df[c].notna().any()]


def encode(df: pd.DataFrame, feats: list[str]):
    """Item level codes for GIST: binary items -> {0,1}; age -> 0..6 (GSHS codes 1..7)."""
    X = df[feats].to_numpy(dtype=float)
    present = ~np.isnan(X)
    codes = np.zeros_like(X, dtype=np.int64)
    levels = []
    for j, f in enumerate(feats):
        col = X[:, j]
        if f == "age":
            codes[:, j] = np.clip(np.nan_to_num(col, nan=1) - 1, 0, 6).astype(int)
            levels.append(7)
        else:
            codes[:, j] = np.nan_to_num(col, nan=0).astype(int)
            levels.append(2)
    return X, codes, present, levels


def split_validation(train_countries: list[str], seed: int, n_val: int = 2):
    rng = np.random.default_rng(seed)
    val = list(rng.choice(sorted(train_countries), size=n_val, replace=False))
    return [c for c in train_countries if c not in val], val


# ----------------------------------------------------------------------------- deep training
def _batches(n, bs, rng):
    idx = rng.permutation(n)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def train_gist(variant, tr, va, te, feats, seed, cfg, modules, log):
    use_gcn, use_bias, use_drop, use_adv = VARIANTS[variant]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Xtr, ctr, ptr, levels = encode(tr, feats)
    _, cva, pva, _ = encode(va, feats)
    _, cte, pte, _ = encode(te, feats)
    A = build_item_graph(Xtr, modules, k=cfg["graph_k"]) if (use_gcn or use_bias) else None
    doms = {c: i for i, c in enumerate(sorted(tr.country.unique()))}
    model = GIST(len(feats), levels, A, d=cfg["d"], layers=cfg["layers"], heads=cfg["heads"],
                 dropout=cfg["dropout"], use_gcn=use_gcn, use_attn_bias=use_bias,
                 n_domains=len(doms) if use_adv else 0, adv_lambda=cfg["adv_lambda"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    ytr = torch.tensor(tr.y.to_numpy(), dtype=torch.float32)
    dtr = torch.tensor(tr.country.map(doms).to_numpy(), dtype=torch.long)
    ctr_t, ptr_t = torch.tensor(ctr), torch.tensor(ptr)

    def predict(c, p):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(c), 4096):
                lo, _ = model(torch.tensor(c[i:i + 4096], device=dev), torch.tensor(p[i:i + 4096], device=dev))
                out.append(torch.sigmoid(lo).cpu().numpy())
        return np.concatenate(out)

    best, best_state, wait = np.inf, None, 0
    yva = va.y.to_numpy()
    for ep in range(cfg["max_epochs"]):
        model.train()
        t0 = time.time()
        for b in _batches(len(ytr), cfg["batch"], rng):
            pres = ptr_t[b].clone()
            if use_drop:
                keep = torch.rand(pres.shape) > cfg["item_drop"]
                pres = pres & keep
            lo, dom = model(ctr_t[b].to(dev), pres.to(dev))
            loss = F.binary_cross_entropy_with_logits(lo, ytr[b].to(dev))
            if dom is not None:
                loss = loss + F.cross_entropy(dom, dtr[b].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
        pv = np.clip(predict(cva, pva), 1e-6, 1 - 1e-6)
        vloss = -np.mean(yva * np.log(pv) + (1 - yva) * np.log(1 - pv))
        log(f"  {variant} seed{seed} ep{ep} val_logloss={vloss:.4f} ({time.time()-t0:.0f}s)")
        if vloss < best - 1e-4:
            best, wait = vloss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    return predict(cte, pte)


def tab_matrix(df, feats, means=None):
    X = df[feats].to_numpy(dtype=float)
    miss = np.isnan(X).astype(float)
    if means is None:
        means = np.nanmean(X, 0)
        means = np.where(np.isnan(means), 0, means)
    Xi = np.where(np.isnan(X), means, X)
    return np.hstack([Xi, miss]), means


def train_mlp(tr, va, te, feats, seed, cfg, log):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Xtr, m = tab_matrix(tr, feats)
    Xva, _ = tab_matrix(va, feats, m)
    Xte, _ = tab_matrix(te, feats, m)
    model = MLP(Xtr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    Xt, yt = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(tr.y.to_numpy(), dtype=torch.float32)
    best, state, wait = np.inf, None, 0
    for ep in range(cfg["max_epochs"]):
        model.train()
        for b in _batches(len(yt), cfg["batch"], rng):
            loss = F.binary_cross_entropy_with_logits(model(Xt[b]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(torch.tensor(Xva, dtype=torch.float32))).numpy().clip(1e-6, 1 - 1e-6)
        yv = va.y.to_numpy()
        vl = -np.mean(yv * np.log(pv) + (1 - yv) * np.log(1 - pv))
        if vl < best - 1e-4:
            best, wait, state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg["patience"]:
                break
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(Xte, dtype=torch.float32))).numpy()


# ----------------------------------------------------------------------------- classical baselines
def train_classical(name, tr, va, te, feats, seed):
    if name == "LogReg":
        from sklearn.linear_model import LogisticRegression
        Xtr, m = tab_matrix(tr, feats)
        best = None
        for C in (0.01, 0.1, 1.0):  # chosen on source-validation countries
            lr = LogisticRegression(C=C, max_iter=2000).fit(Xtr, tr.y)
            pv = lr.predict_proba(tab_matrix(va, feats, m)[0])[:, 1].clip(1e-6, 1 - 1e-6)
            yv = va.y.to_numpy()
            ll = -np.mean(yv * np.log(pv) + (1 - yv) * np.log(1 - pv))
            if best is None or ll < best[0]:
                best = (ll, lr)
        return best[1].predict_proba(tab_matrix(te, feats, m)[0])[:, 1]
    if name == "RandomForest":
        from sklearn.ensemble import RandomForestClassifier
        Xtr, m = tab_matrix(tr, feats)
        rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=20, n_jobs=-1, random_state=seed).fit(Xtr, tr.y)
        return rf.predict_proba(tab_matrix(te, feats, m)[0])[:, 1]
    if name == "XGBoost":
        import xgboost as xgb
        m = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=4, subsample=0.8,
                              colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
                              early_stopping_rounds=50, eval_metric="logloss", random_state=seed, n_jobs=4)
        m.fit(tr[feats], tr.y, eval_set=[(va[feats], va.y)], verbose=False)
        return m.predict_proba(te[feats])[:, 1]
    if name == "LightGBM":
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=15, subsample=0.8,
                               subsample_freq=1, colsample_bytree=0.8, min_child_samples=50,
                               random_state=seed, verbose=-1, n_jobs=4)
        m.fit(tr[feats], tr.y, eval_set=[(va[feats], va.y)], callbacks=[lgb.early_stopping(50, verbose=False)])
        return m.predict_proba(te[feats])[:, 1]
    raise ValueError(name)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--target", default="suic_ideation")
    ap.add_argument("--test-countries", nargs="*", default=None, help="default: every country (full LOCO)")
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--models", nargs="*", default=["LogReg", "RandomForest", "XGBoost", "LightGBM", "MLP",
                                                     "SetTransformer", "GIST", "GIST+adv", "GIST-noGCN",
                                                     "GIST-noBias", "GIST-noDrop"])
    ap.add_argument("--out", default="results")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    cfg = dict(DEFAULTS)
    if args.max_epochs:
        cfg["max_epochs"] = args.max_epochs
    torch.set_num_threads(args.threads)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / f"log_{args.target}.txt", "a")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    df = pd.read_parquet(args.data) if args.data.endswith(".parquet") else pd.read_csv(args.data)
    df = df[df[args.target].notna()].copy()
    df["y"] = df[args.target].astype(int)
    feats = feature_list(args.target, df)
    modules = [ITEMS[f][0] if f in ITEMS else "demo" for f in feats]
    countries = sorted(df.country.unique())
    tests = args.test_countries or countries
    log(f"target={args.target} n={len(df)} countries={countries} features={len(feats)}")

    rows = []
    for tc in tests:
        te = df[df.country == tc]
        src = [c for c in countries if c != tc]
        for seed in args.seeds:
            trc, vac = split_validation(src, seed)
            tr, va = df[df.country.isin(trc)], df[df.country.isin(vac)]
            for name in args.models:
                done = out / f"run_{args.target}_{tc}_{name}_s{seed}.json"
                if done.exists():
                    rows.append(json.load(open(done)))
                    continue
                t0 = time.time()
                if name in VARIANTS:
                    p = train_gist(name, tr, va, te, feats, seed, cfg, modules, log)
                elif name == "MLP":
                    p = train_mlp(tr, va, te, feats, seed, cfg, log)
                else:
                    p = train_classical(name, tr, va, te, feats, seed)
                y = te.y.to_numpy()
                met = all_metrics(y, p, te.weight.to_numpy() if "weight" in te else None)
                lo, hi = cluster_bootstrap(y, p, te.psu.fillna("NA").astype(str).to_numpy(), B=args.bootstrap, seed=seed)
                met.update(dict(model=name, test_country=tc, seed=seed, val_countries="|".join(vac),
                                auroc_lo=lo, auroc_hi=hi, secs=time.time() - t0))
                met = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in met.items()}
                json.dump(met, open(done, "w"))
                rows.append(met)
                log(f"{tc} seed{seed} {name:15s} AUROC={met['auroc']:.4f} [{lo:.3f},{hi:.3f}] "
                    f"AUPRC={met['auprc']:.4f} Brier={met['brier']:.4f} ECE={met['ece']:.4f} ({met['secs']:.0f}s)")
                np.save(out / f"pred_{args.target}_{tc}_{name}_s{seed}.npy", p)
                pd.DataFrame(rows).to_csv(out / f"metrics_{args.target}.csv", index=False)
    json.dump(cfg, open(out / "config.json", "w"), indent=1)


if __name__ == "__main__":
    main()
