"""SYNTHETIC data for testing the code path ONLY. Never report results from it."""
import numpy as np
import pandas as pd

from harmonize import ITEMS

rng = np.random.default_rng(0)
rows = []
for ci, c in enumerate(["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]):
    n = 1500
    z = rng.normal(size=n)
    d = {}
    for k, it in enumerate(ITEMS):
        d[it] = (rng.random(n) < 1 / (1 + np.exp(-(-1.5 + 0.8 * z * ((k % 3) - 1) + 0.2 * ci)))).astype(float)
    d["suic_ideation"] = (rng.random(n) < 1 / (1 + np.exp(-(-2 + 1.2 * z)))).astype(float)
    if c == "AAA":
        for it in ["par_homework", "par_understand", "par_know", "par_privacy", "truancy"]:
            d[it] = np.nan
    df = pd.DataFrame(d)
    df["age"] = rng.integers(1, 8, n); df["female"] = rng.integers(0, 2, n)
    df["weight"] = 1.0; df["psu"] = [f"{c}_{i % 40}" for i in range(n)]; df["country"] = c; df["year"] = 2015
    rows.append(df)
pd.concat(rows).to_parquet("/tmp/synthetic_smoke.parquet")
print("wrote /tmp/synthetic_smoke.parquet (synthetic, code test only)")
