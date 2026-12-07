"""3.6 Shared encoder: temporal encoding -> sensor graph -> memory module."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SensorTemporalEncoder(nn.Module):
    """Bi-LSTM + self-attention shared by all sensors; returns h_{t,d} of size `hidden`."""

    def __init__(self, hidden: int = 32, heads: int = 2, dropout: float = 0.1):
        super().__init__()
        assert hidden % 2 == 0
        self.lstm = nn.LSTM(1, hidden // 2, batch_first=True, bidirectional=True)
        self.attn = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(hidden)

    def sequence(self, x: torch.Tensor) -> torch.Tensor:       # x: (B, T, D) -> (B*D, T, hidden)
        B, T, D = x.shape
        s = x.permute(0, 2, 1).reshape(B * D, T, 1)            # each sensor is its own sequence
        h, _ = self.lstm(s)
        a, _ = self.attn(h, h, h, need_weights=False)
        return self.norm(h + a)

    def forward(self, x: torch.Tensor) -> torch.Tensor:        # x: (B, T, D)
        B, _, D = x.shape
        return self.sequence(x).mean(dim=1).view(B, D, -1)     # (B, D, hidden)


class SensorGAT(nn.Module):
    """Single-head graph attention over the D sensor nodes with a fixed adjacency (Eq. 4).

    A self-loop is always present, so a node with no neighbour (e.g. Pressure) uses only itself.
    """

    def __init__(self, dim: int, n_nodes: int, adj: torch.Tensor | None = None):
        super().__init__()
        self.W = nn.Linear(dim, dim, bias=False)
        self.a_src = nn.Parameter(torch.randn(dim) * 0.1)
        self.a_dst = nn.Parameter(torch.randn(dim) * 0.1)
        adj = torch.zeros(n_nodes, n_nodes, dtype=torch.bool) if adj is None else adj.bool()
        self.register_buffer("mask", adj | torch.eye(n_nodes, dtype=torch.bool))

    def forward(self, h: torch.Tensor) -> torch.Tensor:        # (B, N, dim), N nodes
        wh = self.W(h)
        e = (wh @ self.a_src).unsqueeze(2) + (wh @ self.a_dst).unsqueeze(1)   # e[b, i, j]
        e = F.leaky_relu(e, 0.2).masked_fill(~self.mask, float("-inf"))
        att = torch.softmax(e, dim=-1)
        return F.elu(att @ wh)                                 # g_{t,d}


def temporal_band_adjacency(T: int, width: int = 1) -> torch.Tensor:
    """Time-step graph inside a window: step i is linked to steps j with 0 < |i - j| <= width."""
    i = torch.arange(T)
    d = (i[:, None] - i[None, :]).abs()
    return (d > 0) & (d <= width)


class TemporalGAT(nn.Module):
    """Time-oriented GAT (after MTAD-GAT, Zhao et al. 2020): for every sensor, the T time steps
    of the window are the nodes, adjacent steps are linked. Output is pooled over time."""

    def __init__(self, dim: int, T: int, width: int = 1):
        super().__init__()
        self.gat = SensorGAT(dim, T, temporal_band_adjacency(T, width))

    def forward(self, h_seq: torch.Tensor, B: int, D: int) -> torch.Tensor:   # (B*D, T, dim)
        return self.gat(h_seq).mean(dim=1).view(B, D, -1)                    # (B, D, dim)


class MemoryModule(nn.Module):
    """Eqs. (5)-(6): N learnable slots, cosine addressing, entropy for L_ent."""

    def __init__(self, dim: int, n_slots: int = 16, temperature: float = 0.1):
        super().__init__()
        self.M = nn.Parameter(torch.randn(n_slots, dim) * 0.1)
        self.temperature = temperature

    def forward(self, g: torch.Tensor):                        # (B, D, dim)
        sim = F.normalize(g, dim=-1) @ F.normalize(self.M, dim=-1).T          # (B, D, N)
        w = torch.softmax(sim / self.temperature, dim=-1)
        m_hat = w @ self.M
        ent = -(w * torch.log(w + 1e-12)).sum(-1).mean()
        return torch.cat([g, m_hat], dim=-1), ent, w           # z_{t,d} = [g; m_hat]
