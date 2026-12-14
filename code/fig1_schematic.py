import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
import numpy as np
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7})
OUT = '/mnt/project-files/q1-hybrid-transformer/manuscript/figures/'
fig, ax = plt.subplots(figsize=(7.1, 2.9)); ax.set_xlim(0, 100); ax.set_ylim(0, 42); ax.axis('off')
INK, MUT, BLU, GRY = '#222222', '#666666', '#257de0', '#f2f2f2'
def box(x, y, w, h, title, body=None, fc=GRY, ec='#bbbbbb'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.3,rounding_size=1.2', fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h - 2.2, title, ha='center', va='top', fontsize=6.4, fontweight='bold', color=INK)
    if body: ax.text(x + w / 2, y + h - 5.6, body, ha='center', va='top', fontsize=5.3, color=MUT, linespacing=1.35)
def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=8, lw=0.9, color='#555555'))
# (a) questionnaires
box(0.5, 14, 17, 26, '(a) Responses')
rng = np.random.default_rng(3)
for r, (lab, miss) in enumerate([('Country A', []), ('Country B', [1, 4]), ('Target', [2, 3, 6])]):
    y = 33 - r * 6.5; ax.text(2, y + 1.2, lab, fontsize=5.3, color=MUT)
    for j in range(8):
        c = '#ffffff' if j in miss else ('#9cc3f0' if rng.random() > 0.6 else BLU)
        ax.add_patch(plt.Rectangle((2 + j * 1.75, y - 2.3), 1.45, 2.3, fc=c, ec='#999999', lw=0.4, ls=':' if j in miss else '-'))
ax.text(9, 15.3, 'white = item not fielded', ha='center', fontsize=5.2, color=MUT)
arrow(18.2, 27, 21.5, 27)
# (b) tokens
box(22, 14, 17, 26, '(b) Set tokens', 'one token per\nanswered item\n$t_j = e_j + u_{j,v}$\nabsent items → no token\n(key-padding mask)\n\nitem dropout p = 0.15\nduring training')
arrow(39.7, 27, 43, 27)
# (c) item graph + GCN
box(43.5, 14, 19, 26, '(c) Item graph', '|φ| top-5 neighbours\n+ same-module links\n(source countries only)')
pos = {0: (48, 21.5), 1: (51.5, 24), 2: (55.5, 22), 3: (50.5, 19.5), 4: (57.5, 25), 5: (54.5, 26.5)}
for a, b in [(0, 1), (1, 2), (0, 3), (2, 3), (2, 4), (4, 5), (1, 5)]:
    ax.plot(*zip(pos[a], pos[b]), color='#9cc3f0', lw=0.9, zorder=1)
for p in pos.values(): ax.add_patch(Circle(p, 0.9, fc=BLU, ec='white', lw=0.6, zorder=2))
ax.text(53, 15.2, '2-layer residual GCN\non item embeddings $e_j$', ha='center', fontsize=5.3, color=MUT)
arrow(63.2, 27, 66.5, 27)
# (d) transformer
box(67, 14, 17, 26, '(d) Encoder', '[CLS] + tokens\n2 pre-LN layers, 4 heads\n\nattention logits +\n$\\beta_h \\tilde{A}_{ij}$ per head\n(Graphormer-style bias)')
arrow(84.7, 27, 88, 27)
box(88.5, 16, 11, 22, '(e) Output', 'MLP head\non [CLS]\n→ risk of\nideation')
# protocol strip
ax.add_patch(FancyBboxPatch((0.5, 0.8), 99, 9.2, boxstyle='round,pad=0.3,rounding_size=1.2', fc='#ffffff', ec='#bbbbbb', lw=0.8))
ax.text(2, 8.0, 'Evaluation: leave-one-country-out', fontsize=7, fontweight='bold', color=INK)
ax.text(2, 4.6, '16 countries, 19 surveys. Target country withheld entirely; per seed, 2 source countries for early stopping, the rest for training.\n'
        'Comparators: logistic regression, random forest, XGBoost, LightGBM, MLP, set Transformer (same tokens, no graph, no item dropout).', fontsize=5.5, color=MUT, va='center', linespacing=1.4)
fig.savefig(OUT + 'fig1_gist.png', dpi=300, bbox_inches='tight'); fig.savefig(OUT + 'fig1_gist.pdf', bbox_inches='tight'); print('ok')
