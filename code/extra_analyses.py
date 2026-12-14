"""Table 1, decision curves, subgroup discrimination (TRIPOD+AI items)."""
import glob, json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
df = pd.read_parquet('harmonised.parquet')
# Table 1
def wmean(x, w):
    m = x.notna() & w.notna(); return np.average(x[m], weights=w[m]) if m.any() else np.nan
from harmonize import ITEMS
t1 = []
for s, g in df.groupby('survey'):
    t1.append(dict(survey=s, n=len(g), n_valid_outcome=int(g.suic_ideation.notna().sum()), n_psu=g.psu.nunique(),
                   female_pct=round(100 * g.female.mean(), 1), ideation_unweighted_pct=round(100 * g.suic_ideation.mean(), 1),
                   ideation_weighted_pct=round(100 * wmean(g.suic_ideation, g.weight), 1),
                   lonely_weighted_pct=round(100 * wmean(g.lonely, g.weight), 1), bullied_weighted_pct=round(100 * wmean(g.bullied, g.weight), 1),
                   items_fielded=int(sum(g[i].notna().any() for i in ITEMS if i not in ('suic_ideation',)))))
T1 = pd.DataFrame(t1); T1.to_csv('/mnt/project-files/q1-hybrid-transformer/results/table1_surveys.csv', index=False); print(T1.to_string())
print('total n', T1.n.sum(), 'valid', T1.n_valid_outcome.sum())
# decision curves + subgroups
d = df[df.suic_ideation.notna()]
rows, sub = [], []
for tc in ['KHM', 'VNM']:
    te = d[d.country == tc]; y = te.suic_ideation.astype(int).to_numpy()
    P = {m: np.mean([np.load(f) for f in glob.glob(f'results_main/pred_suic_ideation_{tc}_{m}_s*.npy')], 0) for m in ['GIST', 'XGBoost', 'LogReg', 'SetTransformer']}
    n = len(y); prev = y.mean()
    for t in np.arange(0.02, 0.41, 0.01):
        rows.append(dict(tc=tc, thr=round(t, 2), model='treat_all', nb=prev - (1 - prev) * t / (1 - t)))
        for m, p in P.items():
            tp = ((p >= t) & (y == 1)).sum(); fp = ((p >= t) & (y == 0)).sum()
            rows.append(dict(tc=tc, thr=round(t, 2), model=m, nb=tp / n - fp / n * t / (1 - t), flagged=(p >= t).mean(),
                             sens=tp / max(y.sum(), 1), ppv=tp / max(tp + fp, 1)))
    for name, mask in [('female', te.female == 1), ('male', te.female == 0), ('age<=14', te.age <= 3), ('age>=15', te.age >= 4)]:
        mk = mask.to_numpy()
        for m, p in P.items():
            sub.append(dict(tc=tc, group=name, model=m, n=int(mk.sum()), prev=round(y[mk].mean(), 3), auroc=round(roc_auc_score(y[mk], p[mk]), 4),
                            mean_pred=round(p[mk].mean(), 3)))
DC = pd.DataFrame(rows); DC.to_csv('/mnt/project-files/q1-hybrid-transformer/results/decision_curves.csv', index=False)
print(DC[DC.thr.isin([0.05, 0.1, 0.15, 0.2])].pivot_table(index=['tc', 'thr'], columns='model', values='nb').round(4).to_string())
print(DC[(DC.thr.isin([0.1, 0.2])) & (DC.model.isin(['GIST', 'XGBoost']))][['tc', 'thr', 'model', 'flagged', 'sens', 'ppv']].round(3).to_string())
S = pd.DataFrame(sub); S.to_csv('/mnt/project-files/q1-hybrid-transformer/results/subgroups.csv', index=False); print(S.pivot_table(index=['tc', 'group', 'n', 'prev'], columns='model', values='auroc').to_string())
