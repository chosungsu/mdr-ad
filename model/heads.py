"""3.6 Heads sharing Z_t, and the adversarial discriminator."""
from __future__ import annotations

import torch
import torch.nn as nn


def mlp(n_in: int, n_out: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, n_out))


class VAEReconHead(nn.Module):
    """Eq. (7): reconstruction with reparameterisation; the mean is used in eval mode."""

    def __init__(self, n_in: int, T: int, D: int, latent: int, hidden: int):
        super().__init__()
        self.T, self.D = T, D
        self.to_stats = nn.Linear(n_in, 2 * latent)
        self.dec = mlp(latent, T * D, hidden)

    def forward(self, z: torch.Tensor):
        mu, logvar = self.to_stats(z).chunk(2, dim=-1)
        logvar = logvar.clamp(-10, 10)
        if self.training:
            u = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        else:
            u = mu
        return self.dec(u).view(-1, self.T, self.D), mu, logvar


class Discriminator(nn.Module):
    """Dis_xi: real window vs reconstruction (outputs a logit)."""

    def __init__(self, T: int, D: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(T * D, hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden), nn.LeakyReLU(0.2), nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)
