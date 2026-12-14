"""Graph-informed set Transformer for heterogeneous school-survey items (GIST).

Each observed questionnaire item becomes one token; unobserved items are simply
absent from the token set, so countries that asked different subsets of the
GSHS core questionnaire share one model without imputation. An item graph,
estimated from the source countries, enters the model twice:
  (1) a 2-layer GCN contextualises the item-identity embeddings, and
  (2) the normalised adjacency is added as a learnable per-head bias to the
      self-attention logits (Graphormer-style structural bias).
Optional components used in ablations: random item dropout during training
(simulates questionnaire heterogeneity) and a country-adversarial head with a
gradient-reversal layer.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- graph
def build_item_graph(X: np.ndarray, modules: list[str], k: int = 5, min_pairs: int = 200) -> np.ndarray:
    """Item-item adjacency from source data only.

    Edge weight = |phi| (Pearson correlation of two binary items, computed on
    rows where both are observed). Each item keeps its top-k neighbours; items
    of the same questionnaire module are also linked with weight 0.5*mean|phi|.
    Returns a symmetric, self-looped, symmetrically normalised matrix.
    """
    n_items = X.shape[1]
    phi = np.zeros((n_items, n_items))
    obs = ~np.isnan(X)
    for i in range(n_items):
        for j in range(i + 1, n_items):
            m = obs[:, i] & obs[:, j]
            if m.sum() < min_pairs:
                continue
            a, b = X[m, i], X[m, j]
            if a.std() == 0 or b.std() == 0:
                continue
            phi[i, j] = phi[j, i] = abs(np.corrcoef(a, b)[0, 1])
    A = np.zeros_like(phi)
    for i in range(n_items):
        nbr = np.argsort(-phi[i])[:k]
        A[i, nbr] = phi[i, nbr]
    A = np.maximum(A, A.T)
    mean_phi = phi[phi > 0].mean() if (phi > 0).any() else 0.1
    for i in range(n_items):
        for j in range(n_items):
            if i != j and modules[i] == modules[j] and modules[i] != "demo":
                A[i, j] = max(A[i, j], 0.5 * mean_phi)
    A = A + np.eye(n_items)
    d = A.sum(1)
    Dm = np.diag(1.0 / np.sqrt(d))
    return Dm @ A @ Dm


# ----------------------------------------------------------------------------- layers
class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class GCN(nn.Module):
    def __init__(self, d: int, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.lins = nn.ModuleList([nn.Linear(d, d) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)

    def forward(self, H: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        for lin in self.lins:
            H = H + self.drop(F.gelu(lin(A @ H)))  # residual keeps item identity
        return H


class BiasedEncoderLayer(nn.Module):
    """Pre-LN Transformer layer whose attention logits receive a structural bias."""

    def __init__(self, d: int, heads: int, ff: int, dropout: float):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.drop = nn.Dropout(dropout)
        self.attn_drop = nn.Dropout(dropout)

    def forward(self, x, key_pad, bias):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(self.dk)  # B,h,T,T
        if bias is not None:
            logits = logits + bias
        logits = logits.masked_fill(key_pad[:, None, None, :], float("-inf"))
        att = self.attn_drop(torch.softmax(logits, -1))
        y = (att @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.drop(self.out(y))
        return x + self.drop(self.ff(self.ln2(x))), att


# ----------------------------------------------------------------------------- model
class GIST(nn.Module):
    def __init__(self, n_items: int, n_levels: list[int], A: np.ndarray | None,
                 d: int = 64, layers: int = 3, heads: int = 4, dropout: float = 0.1,
                 use_gcn: bool = True, use_attn_bias: bool = True,
                 n_domains: int = 0, adv_lambda: float = 0.1):
        super().__init__()
        self.n_items = n_items
        self.item = nn.Parameter(torch.randn(n_items, d) * 0.02)
        self.offsets = torch.tensor(np.concatenate([[0], np.cumsum(n_levels)[:-1]]), dtype=torch.long)
        self.val = nn.Embedding(int(sum(n_levels)), d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.use_gcn = use_gcn and A is not None
        self.use_bias = use_attn_bias and A is not None
        if A is not None:
            self.register_buffer("A", torch.tensor(A, dtype=torch.float32))
        else:
            self.A = None
        self.gcn = GCN(d) if self.use_gcn else None
        self.bias_scale = nn.Parameter(torch.ones(heads)) if self.use_bias else None
        self.layers = nn.ModuleList([BiasedEncoderLayer(d, heads, 2 * d, dropout) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))
        self.adv = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, n_domains)) if n_domains > 1 else None
        self.adv_lambda = adv_lambda

    def forward(self, codes: torch.Tensor, present: torch.Tensor):
        """codes: B x F long (level index per item, any value where absent); present: B x F bool."""
        B = codes.shape[0]
        item = self.gcn(self.item, self.A) if self.use_gcn else self.item
        tok = item.unsqueeze(0) + self.val(codes.clamp(min=0) + self.offsets.to(codes.device))
        x = torch.cat([self.cls.expand(B, -1, -1), tok], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=codes.device), ~present], 1)
        bias = None
        if self.use_bias:
            T = self.n_items + 1
            Ab = torch.zeros(T, T, device=codes.device)
            Ab[1:, 1:] = self.A
            bias = self.bias_scale.view(1, -1, 1, 1) * Ab.view(1, 1, T, T)
        for layer in self.layers:
            x, _ = layer(x, pad, bias)
        z = self.ln(x[:, 0])
        logit = self.head(z).squeeze(-1)
        dom = self.adv(GradReverse.apply(z, self.adv_lambda)) if self.adv is not None else None
        return logit, dom


class MLP(nn.Module):
    """Plain MLP baseline on [values with mean imputation, missingness indicators]."""

    def __init__(self, n_in: int, d: int = 128, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, d), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(d, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)
