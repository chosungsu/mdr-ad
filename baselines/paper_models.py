"""Comparison models with NO public code (checked: arXiv pages, GitHub search):
MGADN (Xiong et al., 2022) and MemAAE (Xiao et al., 2021). Implemented from the papers;
values the papers do not state are marked "chosen here" in each docstring."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------------------------------------------------- MGADN
def _mgda_two(g1: torch.Tensor, g2: torch.Tensor) -> float:
    """MGADN Sec. 3.6: alpha = clip([(g2 - g1)^T g2] / ||g1 - g2||^2, 0, 1) for task 1."""
    d = g1 - g2
    return float(((g2 - g1) * g2).sum().div(d.pow(2).sum().clamp_min(1e-12)).clamp(0, 1))


class MGADN(nn.Module):
    """Xiong et al., 2022. Kept: shared Bi-LSTM (forward/backward states averaged) +
    self-attention, sensor embeddings v_i from the shared output, learned graph = top-k cosine
    similarity per sensor, GDN-style graph attention forecasting head
    h_hat = f([v_i o z_i]), VAE reconstruction head with L1 + KL, MGDA-UB closed form for the two
    tasks w.r.t. the shared output Z (every batch), score = max over sensors and both heads of
    median/IQR-standardised absolute errors (standardised on validation). Window d = 5 as in the
    paper. Not stated, chosen here: hidden 64, embedding 32, top-k = 3 of 6 neighbours.
    Causal: x_t is forecast from x_{t-5..t-1}; the reconstruction error of x_t comes from the
    window ending at t (input of W + 1 steps)."""
    name = "mgadn"
    extra_steps = 1
    standardize = True

    def __init__(self, W: int, D: int, hidden: int = 64, emb: int = 32, topk: int = 3, latent: int = 32,
                 lr: float = 1e-3):
        super().__init__()
        self.W, self.D, self.topk = W, D, min(topk, D - 1)
        self.lstm = nn.LSTM(1, hidden, batch_first=True, bidirectional=True)
        self.attn = nn.MultiheadAttention(hidden, 2, batch_first=True)
        self.embed = nn.Linear(hidden, emb)
        self.Wx = nn.Linear(W, emb, bias=False)
        self.a = nn.Parameter(torch.randn(4 * emb) * 0.1)
        self.f = nn.Sequential(nn.Linear(D * emb, 128), nn.ReLU(), nn.Linear(128, D))
        self.vae_enc = nn.Linear(D * hidden, 2 * latent)
        self.vae_dec = nn.Linear(latent, W * D)
        self.opt = torch.optim.Adam(self.parameters(), lr=lr)

    def _shared(self, w):                                  # (B, W, D) -> Z (B, D, hidden)
        B, W, D = w.shape
        h, _ = self.lstm(w.permute(0, 2, 1).reshape(B * D, W, 1))
        h = 0.5 * (h[..., :h.shape[-1] // 2] + h[..., h.shape[-1] // 2:])
        a, _ = self.attn(h, h, h, need_weights=False)
        return (h + a).mean(1).view(B, D, -1)

    def _heads(self, w, Z, sample=True):
        B = len(w)
        v = self.embed(Z)                                                  # (B, D, emb)
        vn = F.normalize(v, dim=-1)
        sim = vn @ vn.transpose(1, 2)
        sim = sim - 2 * torch.eye(self.D, device=w.device)                 # exclude self
        idx = sim.topk(self.topk, -1).indices
        mask = torch.zeros_like(sim, dtype=torch.bool).scatter_(-1, idx, True)
        mask |= torch.eye(self.D, dtype=torch.bool, device=w.device)       # N(i) U {i}
        wx = self.Wx(w.transpose(1, 2))                                    # (B, D, emb)
        g = torch.cat([v, wx], -1)                                         # g_i = v_i || W x_i
        half = g.shape[-1]
        pi = F.leaky_relu((g @ self.a[:half]).unsqueeze(2) + (g @ self.a[half:]).unsqueeze(1), 0.2)
        alpha = torch.softmax(pi.masked_fill(~mask, float("-inf")), -1)
        z = F.relu(alpha @ wx)
        pred = self.f((v * z).flatten(1))
        mu, logvar = self.vae_enc(Z.flatten(1)).chunk(2, -1)
        logvar = logvar.clamp(-8, 8)
        zz = mu + torch.randn_like(mu) * (0.5 * logvar).exp() if sample else mu
        rec = self.vae_dec(zz).view(B, self.W, self.D)
        kl = (-0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(-1)).mean()
        return pred, rec, kl

    def _losses(self, x):
        past = x[:, :-1]
        Z = self._shared(past)
        pred, rec, kl = self._heads(past, Z)
        l_pred = ((pred - x[:, -1]) ** 2).sum(-1).mean()
        l_rec = kl / past[0].numel() + (rec - past).abs().mean()
        return l_pred, l_rec, Z

    def train_step(self, x, epoch):
        l_pred, l_rec, Z = self._losses(x)
        g1 = torch.autograd.grad(l_pred, Z, retain_graph=True)[0]
        g2 = torch.autograd.grad(l_rec, Z, retain_graph=True)[0]
        a = _mgda_two(g1, g2)
        loss = a * l_pred + (1 - a) * l_rec
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

    @torch.no_grad()
    def val_loss(self, x):
        l_pred, l_rec, _ = self._losses(x)
        return (l_pred + l_rec).item()

    @torch.no_grad()
    def score(self, x):                                    # (B, 2*D) raw errors, standardised later
        past, cur = x[:, :-1], x[:, 1:]
        pred, _, _ = self._heads(past, self._shared(past), sample=False)
        _, rec, _ = self._heads(cur, self._shared(cur), sample=False)
        return torch.cat([(pred - x[:, -1]).abs(), (rec[:, -1] - x[:, -1]).abs()], -1)


# --------------------------------------------------------------------------- MemAAE
class MemAAE(nn.Module):
    """Xiao et al., 2021. Kept: autoencoder whose latents pass through a memory (512 slots,
    w = softmax(psi(z)), z_hat = w M, no attention / shrinkage), discriminator on real vs
    reconstructed windows, LSTM forward and backward prediction branches on the memory latents
    with linearly decaying weights (T - i) / T^2, full loss L_adv + lambda L_rec + g1 L_pred +
    g2 L_back with the SWaT weights (1.1, 1.0, 0.1), score lambda L_rec + g1 L_pred + g2 L_back.
    Latent 16, prediction steps 5, window 32 (paper appendix values). Not stated, chosen here:
    1-D conv encoder/decoder (2 layers, 32 channels, kernel 3), LSTM hidden 32.
    Causal adaptation: forward prediction forecasts the last 5 steps of the window (ending at t)
    from the latents before them; backward prediction forecasts the first 5 steps from the latents
    after them, so nothing after t is used."""
    name = "memaae"

    def __init__(self, W: int, D: int, latent: int = 16, slots: int = 512, steps: int = 5, ch: int = 32,
                 lam: float = 1.1, g1: float = 1.0, g2: float = 0.1, lr: float = 1e-3):
        super().__init__()
        self.W, self.steps, self.lam, self.g1, self.g2 = W, steps, lam, g1, g2
        self.enc = nn.Sequential(nn.Conv1d(D, ch, 3, padding=1), nn.ReLU(), nn.Conv1d(ch, latent, 3, padding=1))
        self.dec = nn.Sequential(nn.Conv1d(latent, ch, 3, padding=1), nn.ReLU(), nn.Conv1d(ch, D, 3, padding=1))
        self.psi = nn.Linear(latent, slots)
        self.M = nn.Parameter(torch.randn(slots, latent) * 0.1)
        self.fwd = nn.LSTM(latent, 32, batch_first=True)
        self.bwd = nn.LSTM(latent, 32, batch_first=True)
        self.fwd_out = nn.Linear(32, D * steps)
        self.bwd_out = nn.Linear(32, D * steps)
        self.disc = nn.Sequential(nn.Conv1d(D, ch, 3, padding=1), nn.ReLU(), nn.Conv1d(ch, latent, 3, padding=1),
                                  nn.ReLU(), nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(latent, 1))
        gen = [p for n, p in self.named_parameters() if not n.startswith("disc")]
        self.opt = torch.optim.Adam(gen, lr=lr)
        self.opt_d = torch.optim.Adam(self.disc.parameters(), lr=lr)
        T = steps
        self.register_buffer("decay", torch.tensor([(T - i) / T ** 2 for i in range(1, T + 1)]))

    def _parts(self, x):                                   # x (B, W, D)
        B, W, D = x.shape
        z = self.enc(x.transpose(1, 2)).transpose(1, 2)    # (B, W, latent)
        zh = torch.softmax(self.psi(z), -1) @ self.M        # memory-retrieved latents
        xh = self.dec(zh.transpose(1, 2)).transpose(1, 2)
        T = self.steps
        _, (hf, _) = self.fwd(zh[:, :W - T])
        pf = self.fwd_out(hf[-1]).view(B, T, D)             # predicts x[W-T .. W-1] (i = 1..T)
        _, (hb, _) = self.bwd(zh[:, T:].flip(1))
        pb = self.bwd_out(hb[-1]).view(B, T, D)             # predicts x[T-1 .. 0]   (i = 1..T)
        return xh, pf, pb

    def _terms(self, x):
        xh, pf, pb = self._parts(x)
        T = self.steps
        rec = (x - xh).flatten(1).norm(dim=1)
        pred = ((x[:, -T:] - pf).norm(dim=-1) * self.decay).sum(-1)
        back = ((x[:, :T].flip(1) - pb).norm(dim=-1) * self.decay).sum(-1)
        return xh, rec, pred, back

    def train_step(self, x, epoch):
        xh, rec, pred, back = self._terms(x)
        d_real, d_fake = self.disc(x.transpose(1, 2)), self.disc(xh.detach().transpose(1, 2))
        l_d = (F.binary_cross_entropy_with_logits(d_real, torch.ones_like(d_real))
               + F.binary_cross_entropy_with_logits(d_fake, torch.zeros_like(d_fake)))
        self.opt_d.zero_grad()
        l_d.backward()
        self.opt_d.step()
        d_fake = self.disc(xh.transpose(1, 2))
        l_adv = F.binary_cross_entropy_with_logits(d_fake, torch.ones_like(d_fake))
        loss = l_adv + (self.lam * rec + self.g1 * pred + self.g2 * back).mean()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

    @torch.no_grad()
    def val_loss(self, x):
        _, rec, pred, back = self._terms(x)
        return (self.lam * rec + self.g1 * pred + self.g2 * back).mean().item()

    @torch.no_grad()
    def score(self, x):
        _, rec, pred, back = self._terms(x)
        return self.lam * rec + self.g1 * pred + self.g2 * back

    @torch.no_grad()
    def channel_errors(self, x):
        """(B, D) per-channel share of the score terms (squared errors, same weights; MDRAD v3 uses it
        to name the channel behind an alert, not for the score)."""
        xh, pf, pb = self._parts(x)
        T = self.steps
        rec = ((x - xh) ** 2).sum(1)
        pred = ((x[:, -T:] - pf) ** 2 * self.decay[:, None]).sum(1)
        back = ((x[:, :T].flip(1) - pb) ** 2 * self.decay[:, None]).sum(1)
        return self.lam * rec + self.g1 * pred + self.g2 * back
