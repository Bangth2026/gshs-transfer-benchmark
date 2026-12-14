"""Full LOCO with five seeds: seed-ensemble metrics per country (predictions averaged over seeds),
KHM/VNM taken from results_main. Writes loco16_*.csv (5-seed) and Wilcoxon tests."""
import glob, json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import wilcoxon
import sys; sys.path.insert(0, 'code')
from metrics import ece
df = pd.read_parquet('harmonised.parquet'); df = df[df.suic_ideation.notna()]
M = ['GIST', 'XGBoost', 'LightGBM', 'LogReg', 'SetTransformer']; OUT = '/mnt/project-files/q1-hybrid-transformer/results/'
rows = []
for tc in sorted(df.country.unique()):
    y = df[df.country == tc].suic_ideation.astype(int).to_numpy(); d = 'results_main' if tc in ('KHM', 'VNM') else 'results_loco'
    for m in M:
        fs = sorted(glob.glob(f'{d}/pred_suic_ideation_{tc}_{m}_s[0-4].npy'))
        p = np.mean([np.load(f) for f in fs], 0)
        rows.append(dict(tc=tc, model=m, n_seeds=len(fs), auroc=roc_auc_score(y, p), auprc=average_precision_score(y, p), ece=ece(y, p)))
R = pd.DataFrame(rows); print(R.groupby('model').n_seeds.agg(['min', 'max']))
for k in ['auroc', 'auprc', 'ece']:
    T = R.pivot(index='tc', columns='model', values=k); T.to_csv(OUT + f'loco16_{k}_5seeds.csv')
    print(k, T.mean().round(4).to_dict())
A = R.pivot(index='tc', columns='model', values='auroc')
for b in ['XGBoost', 'LightGBM', 'LogReg', 'SetTransformer']:
    d = A.GIST - A[b]; print(f'GIST-{b}: mean {d.mean():+.4f}, wins {(d>0).sum()}/16, Wilcoxon p={wilcoxon(d).pvalue:.3f}')
print('range GIST', A.GIST.min().round(3), A.GIST.idxmin(), A.GIST.max().round(3), A.GIST.idxmax())
