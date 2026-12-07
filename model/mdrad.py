"""3.6 Deep representation branch of MDRAD."""
from __future__ import annotations

import torch
import torch.nn as nn

from model.encoder import MemoryModule, SensorGAT, SensorTemporalEncoder, TemporalGAT
from model.heads import VAEReconHead, mlp


class MDRAD(nn.Module):
    def __init__(self, *, T: int, D: int, hidden: int = 32, attn_heads: int = 2,
                 adj: torch.Tensor | None = None, mem_slots: int = 16, mem_temperature: float = 0.1,
                 vae_latent: int = 32, head_hidden: int = 128, dropout: float = 0.1,
                 temporal_gat: bool = True, temporal_gat_width: int = 1,
                 use_memory: bool = True, use_gat: bool = True, use_spatial_gat: bool = True):
        super().__init__()
        self.T, self.D = T, D
        self.temporal = SensorTemporalEncoder(hidden, attn_heads, dropout)
        temporal_gat = temporal_gat and use_gat
        # sensor-oriented (spatial) GAT; A4 removes it alone, use_gat=False removes both GATs
        self.graph = SensorGAT(hidden, D, adj) if (use_gat and use_spatial_gat) else None
        # time-oriented GAT; its output is concatenated with the spatial one: g = [g_s; g_t]
        self.time_graph = TemporalGAT(hidden, T, temporal_gat_width) if temporal_gat else None
        g_dim = hidden * (2 if temporal_gat else 1)
        self.memory = MemoryModule(g_dim, mem_slots, mem_temperature) if use_memory else None
        z_dim = D * (2 if use_memory else 1) * g_dim            # Z_t = all sensors' [g; m_hat]
        self.rec_head = VAEReconHead(z_dim, T, D, vae_latent, head_hidden)   # Eq. (7)
        self.fwd_head = mlp(z_dim, D, head_hidden)                           # Eq. (8)
        self.bwd_head = mlp(z_dim, D, head_hidden)                           # Eq. (9)
        self.dist_head = mlp(z_dim, 1, head_hidden)                          # Eq. (10), logit

    def encode(self, x: torch.Tensor):
        B, _, D = x.shape
        h_seq = self.temporal.sequence(x)                       # (B*D, T, hidden)
        h = h_seq.mean(dim=1).view(B, D, -1)                    # (B, D, hidden)
        g = self.graph(h) if self.graph is not None else h
        if self.time_graph is not None:
            g = torch.cat([g, self.time_graph(h_seq, B, D)], dim=-1)
        if self.memory is None:                                 # A3: no memory
            return g, g.new_zeros(()), None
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
