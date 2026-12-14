"""Attention-bias check for GIST (reviewer round 2, M3).
(1) Unit test: the structural bias changes attention logits by exactly beta_h * A_ij.
(2) Retrain full GIST (seed 0) for KHM and VNM, report learned beta_h per head, the
    magnitude of the bias relative to the content logits, and the change in predictions
    when beta is set to zero at test time."""
import json, sys, numpy as np, pandas as pd, torch
import run_loco as R, models as Mo
from harmonize import ITEMS
torch.set_num_threads(1)
# ---- (1) unit test
torch.manual_seed(0)
lay = Mo.BiasedEncoderLayer(16, 4, 32, 0.0).eval()
x = torch.randn(2, 5, 16); pad = torch.zeros(2, 5, dtype=torch.bool)
A = torch.rand(5, 5); beta = torch.tensor([0.5, 1.0, 2.0, 3.0]); bias = beta.view(1, -1, 1, 1) * A.view(1, 1, 5, 5)
caught = {}
orig = torch.softmax
def grab(t, dim): caught.setdefault('l', []).append(t.detach().clone()); return orig(t, dim)
torch.softmax = grab
lay(x, pad, None); lay(x, pad, bias)
torch.softmax = orig
diff = caught['l'][1] - caught['l'][0]
assert torch.allclose(diff, bias.expand_as(diff), atol=1e-5), "bias not added to logits"
print("unit test passed: logit change equals beta_h * A_ij (max abs error %.1e)" % (diff - bias).abs().max().item())
# ---- (2) learned beta
df = pd.read_parquet("../harmonised.parquet"); df = df[df.suic_ideation.notna()].copy(); df["y"] = df.suic_ideation.astype(int)
feats = R.feature_list("suic_ideation", df); modules = [ITEMS[f][0] if f in ITEMS else "demo" for f in feats]
countries = sorted(df.country.unique()); cap = {}
class G(Mo.GIST):
    def __init__(s, *a, **k): super().__init__(*a, **k); cap['m'] = s
R.GIST = G
out = []
for tc in sys.argv[1:] or ["KHM", "VNM"]:
    te = df[df.country == tc]; trc, vac = R.split_validation([c for c in countries if c != tc], 0)
    tr, va = df[df.country.isin(trc)], df[df.country.isin(vac)]
    p = R.train_gist("GIST", tr, va, te, feats, 0, dict(R.DEFAULTS), modules, lambda s: None)
    m = cap['m'].eval(); b = m.bias_scale.detach().numpy().copy(); Aoff = m.A.numpy() - np.diag(np.diag(m.A.numpy()))
    # content-logit scale on a test batch, and prediction change with beta = 0
    X, codes, present, levels = R.encode(te, feats)
    c = torch.tensor(codes[:4096]); pr = torch.tensor(present[:4096])
    logs = []
    orig = torch.softmax
    def grab2(t, dim): logs.append(t.detach()); return orig(t, dim)
    torch.softmax = grab2
    with torch.no_grad(): l1, _ = m(c, pr)
    torch.softmax = orig
    content = torch.cat([z[torch.isfinite(z)].flatten() for z in logs]).abs()
    with torch.no_grad():
        m.bias_scale.zero_(); l0, _ = m(c, pr)
    p1, p0 = torch.sigmoid(l1).numpy(), torch.sigmoid(l0).numpy()
    from sklearn.metrics import roc_auc_score
    y = te.y.to_numpy()[:4096]
    r = dict(target=tc, beta=[round(float(v), 4) for v in b], A_offdiag_mean=float(Aoff[Aoff > 0].mean()), A_offdiag_max=float(Aoff.max()),
             max_bias=float(np.abs(b).max() * Aoff.max()), median_abs_attention_logit=float(content.median()),
             mean_abs_pred_change=float(np.abs(p1 - p0).mean()), max_abs_pred_change=float(np.abs(p1 - p0).max()),
             auroc_with=float(roc_auc_score(y, p1)), auroc_beta0=float(roc_auc_score(y, p0)))
    print(json.dumps(r), flush=True); out.append(r)
json.dump(out, open("../results_rev/bias_check.json", "w"), indent=1)
