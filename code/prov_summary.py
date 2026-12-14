import glob, json, numpy as np, pandas as pd
from scipy.stats import wilcoxon
R = pd.DataFrame([json.load(open(f)) for f in glob.glob("../results_prov/prov_*.json")])
R.to_csv("../results_rev/provenance_runs.csv", index=False)
C = R.groupby(["test_country", "model"]).mean(numeric_only=True).reset_index()
conds = ["worry_sleep", "lonely", "lonely+worry_sleep", "social", "substance", "violence"]
for c in conds: C[f"shift_{c}"] = C[f"meanpred_{c}"] - C.meanpred_none; C[f"d_{c}"] = C[f"auroc_{c}"] - C.auroc_none
C["OE"] = C.prev / C.meanpred_none; C["abslogOE"] = np.abs(np.log(C.OE))
S = C.groupby("model")[["auroc_none", "abslogOE"] + [f"shift_{c}" for c in conds] + [f"d_{c}" for c in conds]].mean().T
print("countries:", C.groupby("model").size().to_dict()); print(S.round(4).to_string())
P = lambda col: C.pivot(index="test_country", columns="model", values=col)
a = P("auroc_none"); rows = []
for m in ["XGB+mask", "XGB+modmask"]:
    d = a["XGB+prov"] - a[m]; rows.append(dict(test=f"AUROC prov - {m}", mean=d.mean(), n_pos=int((d > 0).sum()), p=wilcoxon(d).pvalue))
d = a["XGB+prov"] - a["XGB"]; rows.append(dict(test="AUROC prov - XGB", mean=d.mean(), n_pos=int((d > 0).sum()), p=wilcoxon(d).pvalue))
for c in ["lonely+worry_sleep", "social"]:
    s = P(f"shift_{c}"); d = s["XGB"].abs() - s["XGB+prov"].abs()
    rows.append(dict(test=f"|shift| XGB - prov ({c})", mean=d.mean(), n_pos=int((d > 0).sum()), p=wilcoxon(d).pvalue))
T = pd.DataFrame(rows); print(T.round(4).to_string()); T.to_csv("../results_rev/provenance_tests.csv", index=False)
L = C[C.test_country.isin(["LAO", "VNM", "KHM"])][["test_country", "model", "prev", "auroc_none", "OE"] + [f"meanpred_{c}" for c in ["lonely+worry_sleep", "social"]]]
L["OE_both_hidden"] = L.prev / L["meanpred_lonely+worry_sleep"]; L["OE_social_hidden"] = L.prev / L.meanpred_social
print(L.round(3).to_string()); L.to_csv("../results_rev/provenance_focus.csv", index=False)
C.to_csv("../results_rev/provenance_country.csv", index=False)
