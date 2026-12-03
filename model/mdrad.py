"""3.6 Deep representation branch of MDRAD."""
from __future__ import annotations

import torch
import torch.nn as nn

from model.encoder import MemoryModule, SensorGAT, SensorTemporalEncoder
from model.heads import VAEReconHead, mlp


class MDRAD(nn.Module):
    def __init__(self, *, T: int, D: int, hidden: int = 32, attn_heads: int = 2,
                 adj: torch.Tensor | None = None, mem_slots: int = 16, mem_temperature: float = 0.1,
                 vae_latent: int = 32, head_hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.T, self.D = T, D
        self.temporal = SensorTemporalEncoder(hidden, attn_heads, dropout)
        self.graph = SensorGAT(hidden, D, adj)
        self.memory = MemoryModule(hidden, mem_slots, mem_temperature)
        z_dim = D * 2 * hidden                                  # Z_t = all sensors' [g; m_hat]
        self.rec_head = VAEReconHead(z_dim, T, D, vae_latent, head_hidden)   # Eq. (7)
        self.fwd_head = mlp(z_dim, D, head_hidden)                           # Eq. (8)
        self.bwd_head = mlp(z_dim, D, head_hidden)                           # Eq. (9)
        self.dist_head = mlp(z_dim, 1, head_hidden)                          # Eq. (10), logit

    def encode(self, x: torch.Tensor):
        h = self.temporal(x)
        g = self.graph(h)
        z, ent, w = self.memory(g)
        return z, ent, w

    def heads(self, z: torch.Tensor) -> dict:
        zf = z.flatten(1)
        x_hat, mu, logvar = self.rec_head(zf)
        return {"x_hat": x_hat, "mu": mu, "logvar": logvar,
                "fwd": self.fwd_head(zf), "bwd": self.bwd_head(zf),
                "p_logit": self.dist_head(zf).squeeze(-1)}

    def forward(self, x: torch.Tensor) -> dict:
        z, ent, w = self.encode(x)
        out = self.heads(z)
        out.update({"z": z, "ent": ent, "mem_w": w})
        return out
