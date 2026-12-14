"""Figures for the v5 manuscript: forest plot (Fig. 2), masking in 16 countries (Fig. 3, optional),
smoothed calibration + decision curves (Fig. 4). Greyscale-readable: distinct markers and line styles."""
import glob, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from statsmodels.nonparametric.smoothers_lowess import lowess
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#666666', 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.5, 'legend.frameon': False})
OUT = sys.argv[1] if len(sys.argv) > 1 else '../figs/'
C = {'GIST': '#1f5fa8', 'XGBoost': '#c4561c', 'LogReg': '#2b8a62'}
LS = {'GIST': '-', 'XGBoost': '--', 'LogReg': ':'}
LBL = {'GIST': 'GIST', 'XGBoost': 'XGBoost', 'LogReg': 'Logistic regression'}
NAMES = {'BGD': 'Bangladesh', 'BRN': 'Brunei', 'BTN': 'Bhutan', 'IDN': 'Indonesia', 'KHM': 'Cambodia', 'LAO': 'Lao PDR', 'LKA': 'Sri Lanka', 'MDV': 'Maldives',
         'MMR': 'Myanmar', 'MNG': 'Mongolia', 'MYS': 'Malaysia', 'NPL': 'Nepal', 'PHL': 'Philippines', 'THA': 'Thailand', 'TLS': 'Timor-Leste', 'VNM': 'Viet Nam'}
# ---- Fig 2: forest plot GIST - XGBoost
D = pd.read_csv('../results_rev/country_diffs.csv'); D = D[D.comparator == 'XGBoost'].sort_values('diff').reset_index(drop=True)
M = pd.read_csv('../results_rev/meta_analysis.csv').set_index('comparator').loc['XGBoost']
fig, ax = plt.subplots(figsize=(3.45, 3.7)); n = len(D)
ax.axvspan(-0.01, 0.01, color='#eeeeee', zorder=0); ax.axvline(0, color='#888888', lw=0.7)
for i, r in D.iterrows():
    y = n - i + 1
    ax.plot([r['diff'] - 1.96 * r.se, r['diff'] + 1.96 * r.se], [y, y], color='black', lw=0.8)
    ax.plot(r['diff'], y, 's', color='black', ms=3.2)
    ax.text(0.0345, y, f"{r.auroc_gist:.3f}", va='center', ha='right', fontsize=6.5)
yp = 0.6
ax.fill([M.lo95, M.pooled, M.hi95, M.pooled], [yp, yp + 0.35, yp, yp - 0.35], color='black')
ax.plot([M.pi_lo, M.pi_hi], [yp - 0.75, yp - 0.75], color='black', lw=0.8)
labels = [NAMES[c] for c in D.country]
ax.set_yticks([n - i + 1 for i in range(n)] + [yp]); ax.set_yticklabels(labels + ['Pooled (RE)'])
for t, c in zip(ax.get_yticklabels(), list(D.country) + ['x']):
    if c in ('KHM', 'VNM') or c == 'x': t.set_fontweight('bold')
ax.set_xlim(-0.03, 0.035); ax.set_ylim(-0.5, n + 2.9)
ax.text(0.0345, n + 2.25, 'GIST\nAUROC', ha='right', va='center', fontsize=6.5)
ax.set_xlabel('AUROC difference, GIST minus XGBoost'); ax.grid(axis='y', visible=False)
fig.tight_layout(); fig.savefig(OUT + 'fig2_forest.pdf'); fig.savefig(OUT + 'fig2_forest.png', dpi=300); plt.close(fig)
if 'only2' in sys.argv: sys.exit()
# ---- Fig 4: smoothed calibration with PSU bootstrap band + decision curves
df = pd.read_parquet('../harmonised.parquet'); df = df[df.suic_ideation.notna()]
DC = pd.read_csv('/mnt/project-files/q1-hybrid-transformer/results/decision_curves.csv')
fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6)); axes = axes.ravel(); rng = np.random.default_rng(0)
for j, (tc, nm) in enumerate([('KHM', 'Cambodia'), ('VNM', 'Viet Nam')]):
    te = df[df.country == tc]; y = te.suic_ideation.astype(int).to_numpy(); psu = te.psu.astype(str).to_numpy(); ax = axes[j]
    lim = 0.5 if tc == 'VNM' else 0.3; grid = np.linspace(0.01, lim * 0.9, 60); ups = np.unique(psu); idx = {u: np.where(psu == u)[0] for u in ups}
    for m in ['GIST', 'XGBoost', 'LogReg']:
        p = np.mean([np.load(f) for f in glob.glob(f'../results_main/pred_suic_ideation_{tc}_{m}_s*.npy')], 0)
        hi = np.quantile(p, 0.99); g = grid[grid <= hi]
        fit = lambda yy, pp: np.interp(g, *lowess(yy, pp, frac=0.75, it=0, delta=0.002, return_sorted=True).T)
        B = []
        for b in range(100):
            s = np.concatenate([idx[u] for u in rng.choice(ups, len(ups))]); B.append(fit(y[s], p[s]))
        B = np.array(B); ax.fill_between(g, np.quantile(B, .025, 0), np.quantile(B, .975, 0), color=C[m], alpha=0.15, lw=0)
        ax.plot(g, fit(y, p), color=C[m], ls=LS[m], lw=1.5, label=LBL[m])
    ax.plot([0, lim], [0, lim], color='#999999', lw=0.8, ls=(0, (1, 2))); ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_title(f'({"ab"[j]}) Calibration, {nm}', fontsize=7.5, loc='left'); ax.set_xlabel('Predicted risk'); ax.set_ylabel('Observed proportion')
    ax = axes[2 + j]; d = DC[DC.tc == tc]
    for m in ['GIST', 'XGBoost', 'LogReg', 'treat_all']:
        dm = d[d.model == m]
        ax.plot(dm.thr, dm.nb, color=C.get(m, '#777777'), lw=1.4 if m != 'treat_all' else 0.9, ls=LS.get(m, '-.'), label=LBL.get(m, 'Treat all'))
    ax.axhline(0, color='#999999', lw=0.8); ax.set_ylim(-0.02, max(0.13, d.nb.max() + 0.01)); ax.set_xlim(0.02, 0.4)
    ax.set_title(f'({"cd"[j]}) Decision curve, {nm}', fontsize=7.5, loc='left'); ax.set_xlabel('Threshold probability'); ax.set_ylabel('Net benefit')
h, l = axes[3].get_legend_handles_labels(); fig.legend(h, l, loc='upper center', ncol=4, fontsize=7, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT + 'fig5_calibration_dca.pdf'); fig.savefig(OUT + 'fig5_calibration_dca.png', dpi=300)
print('ok')
