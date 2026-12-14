"""Ideation prevalence among students who skipped an item vs answered it, in surveys that fielded the item (>50% non-missing).
Unweighted. Supports the mechanism behind the calibration difference in Viet Nam (missing worry_sleep)."""
import pandas as pd
df = pd.read_parquet("../harmonised.parquet"); df = df[df.suic_ideation.notna()]
items = [c for c in df.columns if c not in ("suic_ideation", "suic_plan", "suic_attempt", "age", "female", "weight", "stratum", "psu", "country", "year", "survey")]
rows = []
for it in items:
    fielded = df.groupby("survey")[it].apply(lambda s: s.notna().mean() > 0.5)
    d = df[df.survey.map(fielded)]; m = d[it].isna()
    if m.sum() < 30: continue
    rows.append(dict(item=it, surveys=int(fielded.sum()), n_skipped=int(m.sum()), prev_skipped=d.loc[m, "suic_ideation"].mean(),
                     prev_answered=d.loc[~m, "suic_ideation"].mean()))
r = pd.DataFrame(rows); r["ratio"] = r.prev_skipped / r.prev_answered
r.sort_values("ratio", ascending=False).to_csv("../results_rev/nonresponse_risk.csv", index=False); print(r.round(3).to_string())
