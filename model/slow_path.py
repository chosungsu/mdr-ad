"""MDRAD v2, M1 slow path: 60-min window read as 10-min patches (one process cycle each), a channel-wise
patch encoder, the correlation-graph GAT and a small normal-prototype memory (MEMTO-style K-means
initialisation). Window-level outputs:

  proto[d]  squared distance of channel token d to its nearest prototype (latent deviation)
  rec[d]    mean squared reconstruction error of channel d over the whole window

The v2 window score (group-wise ranks of the two, averaged) was formed in scoring/mdrad_v2.py, now
removed; scoring.mdrad uses SlowPathPatch below as its own-slow-path variant.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.encoder import SensorGAT


class PrototypeMemory(nn.Module):
    """K prototypes; cosine read-out (softmax, temperature) with entropy for sparse addressing, and
    the squared Euclidean distance to the nearest prototype for the score."""

    def __init__(self, dim: int, n_slots: int = 10, temperature: float = 0.1):
        super().__init__()
        self.M = nn.Parameter(torch.randn(n_slots, dim) * 0.1)
        self.temperature = temperature

    @torch.no_grad()
    def init_from(self, centers: torch.Tensor):
        self.M.copy_(centers.to(self.M))

    def forward(self, g: torch.Tensor):                          # (B, D, dim)
        sim = F.normalize(g, dim=-1) @ F.normalize(self.M, dim=-1).T
        w = torch.softmax(sim / self.temperature, dim=-1)        # (B, D, K)
        m_hat = w @ self.M
        ent = -(w * torch.log(w + 1e-12)).sum(-1).mean()
        d2 = ((g.unsqueeze(2) - self.M) ** 2).sum(-1).min(-1).values   # (B, D)
        return m_hat, ent, d2


class SlowPath(nn.Module):
    def __init__(self, *, D: int, L: int = 60, P: int = 10, hidden: int = 32, heads: int = 2,
                 adj: torch.Tensor | None = None, mem_slots: int = 10, mem_temperature: float = 0.1,
                 use_memory: bool = True, dropout: float = 0.1):
        super().__init__()
        assert L % P == 0 and hidden % 2 == 0
        self.L, self.P, self.D, self.n = L, P, D, L // P
        self.patch = nn.Linear(P, hidden)                        # patch embedding, shared by channels
        self.pos = nn.Parameter(torch.randn(self.n, hidden) * 0.02)
        self.chan = nn.Parameter(torch.randn(D, hidden) * 0.02)  # keeps channel tokens apart
        self.lstm = nn.LSTM(hidden, hidden // 2, batch_first=True, bidirectional=True)
        self.attn = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(hidden)
        self.graph = SensorGAT(hidden, D, adj)
        self.memory = PrototypeMemory(hidden, mem_slots, mem_temperature) if use_memory else None
        self.dec = nn.Linear(hidden * (2 if use_memory else 1), L)   # weak (linear) window decoder

    def encode(self, x: torch.Tensor) -> torch.Tensor:          # x: (B, L, D) -> g: (B, D, hidden)
        B = x.shape[0]
        p = x.permute(0, 2, 1).reshape(B * self.D, self.n, self.P)
        h = self.patch(p) + self.pos
        h, _ = self.lstm(h)
        a, _ = self.attn(h, h, h, need_weights=False)
        h = self.norm(h + a).mean(1).view(B, self.D, -1) + self.chan
        return self.graph(h) + h                                 # residual keeps the channel identity

    def forward(self, x: torch.Tensor) -> dict:
        g = self.encode(x)
        if self.memory is None:
            z, ent, d2 = g, g.new_zeros(()), g.new_zeros(g.shape[:2])
        else:
            m_hat, ent, d2 = self.memory(g)
            z = torch.cat([g, m_hat], -1)
        x_hat = self.dec(z).permute(0, 2, 1)                     # (B, L, D)
        return {"x_hat": x_hat, "g": g, "ent": ent, "proto": d2,
                "rec": ((x - x_hat) ** 2).mean(1)}               # (B, D)


class SlowPathPatch(nn.Module):
    """MDRAD v3 variant (own slow path, revised): the v2 slow path with the three fixes of the review
    (2026-12-07):
      * one token per (channel, 10-min patch) is kept (no mean over the window), the correlation GAT
        runs over channels within each patch;
      * the decoder sees only the prototype read-out (no bypass around the memory), so a token that
        drifts away from every prototype cannot be reconstructed and the error rises;
      * every patch is reconstructed from its own token (MLP, hidden -> P).
    Window outputs: proto[d] = mean over patches of the squared distance of token (d, patch) to its
    nearest prototype; rec[d] = mean squared reconstruction error of channel d over the window."""

    def __init__(self, *, D: int, L: int = 60, P: int = 10, hidden: int = 32, heads: int = 2,
                 adj: torch.Tensor | None = None, mem_slots: int = 32, mem_temperature: float = 0.1,
                 dropout: float = 0.1):
        super().__init__()
        assert L % P == 0 and hidden % 2 == 0
        self.L, self.P, self.D, self.n = L, P, D, L // P
        self.patch = nn.Linear(P, hidden)
        self.pos = nn.Parameter(torch.randn(self.n, hidden) * 0.02)
        self.chan = nn.Parameter(torch.randn(D, hidden) * 0.02)
        self.lstm = nn.LSTM(hidden, hidden // 2, batch_first=True, bidirectional=True)
        self.attn = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(hidden)
        self.graph = SensorGAT(hidden, D, adj)
        self.memory = PrototypeMemory(hidden, mem_slots, mem_temperature)
        self.dec = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, P))

    def encode(self, x: torch.Tensor) -> torch.Tensor:          # x: (B, L, D) -> g: (B, D, n, hidden)
        B, D, n = x.shape[0], self.D, self.n
        p = x.permute(0, 2, 1).reshape(B * D, n, self.P)
        h = self.patch(p) + self.pos
        h, _ = self.lstm(h)
        a, _ = self.attn(h, h, h, need_weights=False)
        h = self.norm(h + a).view(B, D, n, -1) + self.chan[:, None, :]
        hg = h.permute(0, 2, 1, 3).reshape(B * n, D, -1)        # channels of one patch
        hg = self.graph(hg) + hg
        return hg.view(B, n, D, -1).permute(0, 2, 1, 3)

    def forward(self, x: torch.Tensor) -> dict:
        g = self.encode(x)
        B, D, n, H = g.shape
        m_hat, ent, d2 = self.memory(g.reshape(B, D * n, H))
        x_hat = self.dec(m_hat).view(B, D, n * self.P).permute(0, 2, 1)   # (B, L, D)
        return {"x_hat": x_hat, "g": g, "ent": ent, "proto": d2.view(B, D, n).mean(-1),
                "rec": ((x - x_hat) ** 2).mean(1)}
