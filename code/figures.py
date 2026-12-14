import glob, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#888888', 'axes.labelcolor': '#222222', 'xtick.color': '#444444', 'ytick.color': '#444444',
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6, 'legend.frameon': False})
C = {'GIST': '#257de0', 'XGBoost': '#f47230', 'LogReg': '#00b894', 'LightGBM': '#6a4ce2', 'SetTransformer': '#f2a600'}
MK = {'GIST': 'o', 'XGBoost': 's', 'LogReg': '^', 'LightGBM': 'D', 'SetTransformer': 'v'}
LBL = {'GIST': 'GIST (proposed)', 'XGBoost': 'XGBoost', 'LogReg': 'Logistic regression', 'LightGBM': 'LightGBM', 'SetTransformer': 'Set Transformer'}
OUT = '/mnt/project-files/q1-hybrid-transformer/manuscript/figures/'
NAMES = {'BGD': 'Bangladesh', 'BRN': 'Brunei', 'BTN': 'Bhutan', 'IDN': 'Indonesia', 'KHM': 'Cambodia', 'LAO': 'Lao PDR', 'LKA': 'Sri Lanka', 'MDV': 'Maldives',
         'MMR': 'Myanmar', 'MNG': 'Mongolia', 'MYS': 'Malaysia', 'NPL': 'Nepal', 'PHL': 'Philippines', 'THA': 'Thailand', 'TLS': 'Timor-Leste', 'VNM': 'Viet Nam'}
# Fig 2 LOCO
P = pd.read_csv('/mnt/project-files/q1-hybrid-transformer/results/loco16_auroc_5seeds.csv', index_col=0)
order = P[['GIST', 'XGBoost', 'LogReg', 'LightGBM', 'SetTransformer']].mean(1).sort_values().index
fig, ax = plt.subplots(figsize=(3.45, 3.6))
for k, m in enumerate(['GIST', 'XGBoost', 'LightGBM', 'LogReg', 'SetTransformer']):
    ax.scatter(P.loc[order, m], np.arange(len(order)) + (k - 2) * 0.12, s=14, marker=MK[m], color=C[m], label=LBL[m], zorder=3, linewidths=0)
ax.set_yticks(range(len(order))); ax.set_yticklabels([NAMES[c] for c in order]); ax.set_xlabel('AUROC in held-out country (5 seeds)')
for c in ['KHM', 'VNM']: ax.get_yticklabels()[list(order).index(c)].set_fontweight('bold')
ax.grid(axis='y', visible=False); ax.legend(loc='lower right', fontsize=6.5, handletextpad=0.2)
fig.tight_layout(); fig.savefig(OUT + 'fig2_loco.png', dpi=300); fig.savefig(OUT + 'fig2_loco.pdf')
# Fig 3 robustness
R = pd.DataFrame([json.load(open(f)) for f in glob.glob('results_robust/*.json')])
conds = [('social', 'Social'), ('substance', 'Substance use'), ('violence', 'Violence'), ('hygiene', 'Hunger/hygiene'), ('social+substance', 'Social + substance'), ('random50', 'Random 50% of items')]
fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.2), sharey=True)
ROB = [('GIST', C['GIST'], None, 'GIST (proposed)'), ('GIST-noDrop', '#9cc3f0', '////', 'GIST without item dropout'),
       ('XGBoost', C['XGBoost'], None, 'XGBoost'), ('XGBoost+mask', '#f9b48e', '////', 'XGBoost trained with masking'),
       ('LogReg', C['LogReg'], None, 'Logistic regression'), ('SetTransformer', C['SetTransformer'], None, 'Set Transformer')]
for ax, tc, title in zip(axes, ['KHM', 'VNM'], ['Cambodia', 'Viet Nam']):
    g = R[R.test_country == tc]
    for k, (m, col, hatch, lab) in enumerate(ROB):
        gm = g[g.model == m]; d = np.array([(gm['auroc_' + c] - gm.auroc_none).mean() for c, _ in conds]); s_ = np.array([(gm['auroc_' + c] - gm.auroc_none).std() for c, _ in conds])
        ax.barh(np.arange(len(conds)) + (k - 2.5) * 0.14, d, height=0.13, color=col, hatch=hatch, edgecolor='white', linewidth=0.3, label=lab, xerr=s_, error_kw=dict(lw=0.5, capsize=0.8, ecolor='#555555'))
    ax.set_yticks(range(len(conds))); ax.set_yticklabels([n for _, n in conds]); ax.invert_yaxis(); ax.axvline(0, color='#888888', lw=0.6)
    ax.set_title(title, fontsize=8.5, loc='left'); ax.grid(axis='y', visible=False)
fig.supxlabel('Change in AUROC when the item module is hidden at test time (mean ± SD over three seeds)', fontsize=8, y=0.135)
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=3, fontsize=6.5, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.15, 1, 1)); fig.savefig(OUT + 'fig3_robustness.png', dpi=300); fig.savefig(OUT + 'fig3_robustness.pdf')
# Fig 4 few-shot
F = pd.read_csv('/mnt/project-files/q1-hybrid-transformer/results/fewshot_summary_suic_ideation.csv')
fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.9))
ax = axes[0]
for tc, ls, nm in [('KHM', '-', 'Cambodia'), ('VNM', '--', 'Viet Nam')]:
    for m in ['GIST', 'XGBoost']:
        f = F[(F.tc == tc) & (F.model == m) & (F.method == 'none')]; ax.plot(f.k, f.auroc, ls, color=C[m], lw=2, marker=MK[m], ms=4, label=f'{LBL[m]} transferred, {nm}')
    f = F[(F.tc == tc) & (F.model == 'LocalOnly-LogReg')]; ax.plot(f.k, f.auroc, ls, color='#777777', lw=2, marker='x', ms=4, label=f'Local data only, {nm}')
    ax.fill_between(f.k, f.auroc_lo, f.auroc_hi, color='#777777', alpha=0.12, lw=0)
ax.set_xlabel('Labelled students from target country (k)'); ax.set_ylabel('AUROC on remaining students'); ax.set_xticks([50, 100, 200, 400])
ax = axes[1]
for tc, ls, nm in [('KHM', '-', 'Cambodia'), ('VNM', '--', 'Viet Nam')]:
    for m in ['GIST', 'XGBoost']:
        f0 = F[(F.tc == tc) & (F.model == m) & (F.method == 'none')]; f1 = F[(F.tc == tc) & (F.model == m) & (F.method == 'intercept')]
        ax.plot(f1.k, f1.ece, ls, color=C[m], lw=2, marker=MK[m], ms=4, label=f'{LBL[m]}, recalibrated, {nm}')
        ax.axhline(f0.ece.mean(), color=C[m], lw=0.8, ls=ls, alpha=0.6)
ax.set_xlabel('Labelled students used for intercept recalibration (k)'); ax.set_ylabel('Expected calibration error'); ax.set_xticks([50, 100, 200, 400])
from matplotlib.lines import Line2D
H = [Line2D([], [], color=C['GIST'], marker='o', lw=2, ms=4, label='GIST (proposed), transferred'), Line2D([], [], color=C['XGBoost'], marker='s', lw=2, ms=4, label='XGBoost, transferred'),
     Line2D([], [], color='#777777', marker='x', lw=2, ms=4, label='Logistic regression, local labels only'), Line2D([], [], color='#333333', ls='-', lw=1.5, label='Cambodia'),
     Line2D([], [], color='#333333', ls='--', lw=1.5, label='Viet Nam'), Line2D([], [], color='#888888', lw=0.8, label='Thin line: ECE before recalibration')]
fig.legend(handles=H, loc='lower center', ncol=3, fontsize=6.5, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig(OUT + 'fig4_local_labels.png', dpi=300); fig.savefig(OUT + 'fig4_local_labels.pdf')
# Fig 5 calibration + decision curve
df = pd.read_parquet('harmonised.parquet'); df = df[df.suic_ideation.notna()]
DC = pd.read_csv('/mnt/project-files/q1-hybrid-transformer/results/decision_curves.csv')
fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.4)); axes = axes.ravel()
for j, (tc, nm) in enumerate([('KHM', 'Cambodia'), ('VNM', 'Viet Nam')]):
    y = df[df.country == tc].suic_ideation.astype(int).to_numpy(); ax = axes[j]
    for m in ['GIST', 'XGBoost', 'LogReg']:
        p = np.mean([np.load(f) for f in glob.glob(f'results_main/pred_suic_ideation_{tc}_{m}_s*.npy')], 0)
        q = np.quantile(p, np.linspace(0, 1, 11)); b = np.clip(np.searchsorted(q, p, 'right') - 1, 0, 9)
        ax.plot([p[b == i].mean() for i in range(10)], [y[b == i].mean() for i in range(10)], color=C[m], marker=MK[m], ms=3, lw=1.5, label=LBL[m])
    lim = 0.6 if tc == 'VNM' else 0.35; ax.plot([0, lim], [0, lim], color='#999999', lw=0.8, ls=':'); ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_title(f'Calibration, {nm}', fontsize=7.5, loc='left'); ax.set_xlabel('Predicted risk'); ax.set_ylabel('Observed proportion')
    ax = axes[2 + j]; d = DC[DC.tc == tc]
    for m in ['GIST', 'XGBoost', 'LogReg', 'treat_all']:
        dm = d[d.model == m]; ax.plot(dm.thr, dm.nb, color=C.get(m, '#777777'), lw=1.5 if m != 'treat_all' else 1, ls='-' if m != 'treat_all' else '--', label=LBL.get(m, 'Treat all'))
    ax.axhline(0, color='#999999', lw=0.8); ax.set_ylim(-0.02, max(0.13, d.nb.max() + 0.01)); ax.set_xlim(0.02, 0.4)
    ax.set_title(f'Decision curve, {nm}', fontsize=7.5, loc='left'); ax.set_xlabel('Threshold probability'); ax.set_ylabel('Net benefit')
h, l = axes[3].get_legend_handles_labels(); fig.legend(h, l, loc='upper center', ncol=4, fontsize=7, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(OUT + 'fig5_calibration_dca.png', dpi=300); fig.savefig(OUT + 'fig5_calibration_dca.pdf')
print('ok')
