"""Gated attention-based multiple instance learning (ABMIL; Ilse, Tomczak and Welling, ICML 2018).

A slide is a bag of tile embeddings h_1..h_N. A small network scores each tile,
    a_i = w^T ( tanh(V h_i) * sigmoid(U h_i) ),
the scores are normalised with a softmax over the slide, and the slide embedding is the weighted sum
sum_i softmax(a)_i h_i, which a linear layer turns into class logits. The attention weights show which
tiles the prediction rests on.
"""
from __future__ import annotations

import torch
from torch import nn


class GatedABMIL(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 256, attn_dim: int = 128, n_classes: int = 2, dropout: float = 0.25):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout))
        self.attn_v = nn.Sequential(nn.Linear(hidden, attn_dim), nn.Tanh(), nn.Dropout(dropout))
        self.attn_u = nn.Sequential(nn.Linear(hidden, attn_dim), nn.Sigmoid(), nn.Dropout(dropout))
        self.attn_w = nn.Linear(attn_dim, 1)
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        """x: (N, in_dim) for one slide. Returns logits (1, n_classes) and optionally attention (N,)."""
        h = self.embed(x)
        a = self.attn_w(self.attn_v(h) * self.attn_u(h)).squeeze(-1)
        w = torch.softmax(a, dim=0)
        z = (w.unsqueeze(-1) * h).sum(0, keepdim=True)
        logits = self.head(z)
        return (logits, w) if return_attention else logits


class MeanPoolMIL(nn.Module):
    """Control aggregator: the mean tile embedding, then a linear layer."""

    def __init__(self, in_dim: int, hidden: int = 256, n_classes: int = 2, dropout: float = 0.25, **_):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        logits = self.net(x.mean(0, keepdim=True))
        return (logits, torch.full((x.shape[0],), 1.0 / x.shape[0], device=x.device)) if return_attention else logits


MODELS = {"abmil": GatedABMIL, "meanpool": MeanPoolMIL}


def build(name: str, in_dim: int, **kw) -> nn.Module:
    return MODELS[name](in_dim, **kw)
