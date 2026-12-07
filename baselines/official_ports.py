"""PyTorch ports of comparison models that have public code. Each class follows its repository
(architecture, layer sizes, loss, optimizer, learning rate, batch size, window length, score);
deviations needed for this dataset are listed in the docstring.

  MAD-GAN   LiDan456/MAD-GANs (RGAN.py, model.py, AD.py, DR_discriminator.py, settings/kdd99.txt;
            TF1 -> PyTorch)
  TadGAN    sintel-dev/Orion (orion/primitives/tadgan.py, TadGAN.json, pipelines/verified/tadgan;
            Keras -> PyTorch)
  MTAD-GAT  ML4ITS/mtad-gat-pytorch (no official code exists; this is the widely used
            re-implementation: mtad_gat.py, modules.py, training.py, prediction.py, args.py)
  LSTM-ED   Malhotra et al. 2016 (no official code); KDD-OpenSource/DeepADoTS
            (src/algorithms/lstm_enc_dec_axl.py), already PyTorch

Common to all (because of the size of this dataset, ~6 runs x 125-165 train minutes):
  * inputs are the group-wise scaled data, then min-max scaled with train min / max (as the repos do;
    the two GANs map this to [-1, 1] like their repos);
  * the GANs train for the repository's epoch count and keep the last state (`fixed_epochs`; a GAN
    loss is no model-selection criterion); MTAD-GAT trains at least its epoch count, then stops on
    the validation loss;
  * the score at minute t comes from the window ending at t (causal).
"""
from __future__ import annotations

import math

from scipy.stats import multivariate_normal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvLayer(nn.Module):
    def __init__(self, n_features, kernel_size=7):
        super().__init__()
        self.padding = nn.ConstantPad1d((kernel_size - 1) // 2, 0.0)
        self.conv = nn.Conv1d(n_features, n_features, kernel_size)

    def forward(self, x):
        return F.relu(self.conv(self.padding(x.permute(0, 2, 1)))).permute(0, 2, 1)


class _GATv2(nn.Module):
    """ML4ITS FeatureAttentionLayer / TemporalAttentionLayer with use_gatv2=True, use_bias=True:
    e = a^T LeakyReLU(W [v_i || v_j]) + b_ij, softmax, dropout, h = sigmoid(attention @ v)."""

    def __init__(self, n_nodes, node_dim, dropout, alpha=0.2):
        super().__init__()
        self.lin = nn.Linear(2 * node_dim, 2 * node_dim)
        self.a = nn.Parameter(torch.empty(2 * node_dim, 1))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)
        self.bias = nn.Parameter(torch.zeros(n_nodes, n_nodes))
        self.leakyrelu = nn.LeakyReLU(alpha)
        self.dropout = nn.Dropout(dropout)

    def forward(self, v):                                   # (B, nodes, node_dim)
        K = v.size(1)
        a_input = torch.cat([v.repeat_interleave(K, dim=1), v.repeat(1, K, 1)], dim=2).view(v.size(0), K, K, -1)
        e = torch.matmul(self.leakyrelu(self.lin(a_input)), self.a).squeeze(3) + self.bias
        attention = self.dropout(torch.softmax(e, dim=2))
        return torch.sigmoid(torch.matmul(attention, v))


class MTADGAT(nn.Module):
    """ML4ITS mtad_gat.py / modules.py / args.py defaults: conv (kernel 7) + ReLU, feature GATv2
    (nodes = sensors, embed = window) and temporal GATv2 (nodes = time steps, embed = n_features),
    attention dropout 0.3, concat -> GRU 150 (1 layer) -> h_end; forecasting MLP (3 hidden layers of
    150, ReLU + dropout 0.3) predicting x_t; reconstruction = GRU 150 decoder over h_end repeated
    (the repo's repeat_interleave + view, kept as is) + linear. Loss sqrt(MSE_forecast) +
    sqrt(MSE_recon). Adam 1e-3, batch 256, 30 epochs, window 100. Score: |forecast - x_t| +
    gamma |recon - x_t| (gamma 1) with the reconstruction from the window shifted to end at t,
    mean over sensors. Input: W + 1 steps (forecast from the first W, reconstruction of the last W)."""
    name, window, batch_size, min_epochs, extra_steps = "mtad_gat", 100, 256, 30, 1

    def __init__(self, W: int, D: int, hid: int = 150, dropout: float = 0.3, gamma: float = 1.0, lr: float = 1e-3):
        super().__init__()
        self.W, self.gamma = W, gamma
        self.conv = _ConvLayer(D, 7)
        self.feature_gat = _GATv2(D, W, dropout)
        self.temporal_gat = _GATv2(W, D, dropout)
        self.gru = nn.GRU(3 * D, hid, batch_first=True)
        self.forecast = nn.ModuleList([nn.Linear(hid, hid), nn.Linear(hid, hid), nn.Linear(hid, hid),
                                       nn.Linear(hid, D)])
        self.fc_dropout = nn.Dropout(dropout)
        self.rec_gru = nn.GRU(hid, hid, batch_first=True)
        self.rec_fc = nn.Linear(hid, D)
        self.opt = torch.optim.Adam(self.parameters(), lr=lr)

    def _forward(self, x):                                  # x (B, W, D)
        c = self.conv(x)
        h_feat = self.feature_gat(c.permute(0, 2, 1)).permute(0, 2, 1)
        h_temp = self.temporal_gat(c)
        _, h_end = self.gru(torch.cat([c, h_feat, h_temp], dim=2))
        h_end = h_end[-1]                                   # (B, hid)
        y = h_end
        for i, layer in enumerate(self.forecast):
            y = layer(y)
            if i < len(self.forecast) - 1:
                y = self.fc_dropout(F.relu(y))
        h_rep = h_end.repeat_interleave(self.W, dim=1).view(x.size(0), self.W, -1)
        r, _ = self.rec_gru(h_rep)
        return y, self.rec_fc(r)

    def _loss(self, x):
        past = x[:, :-1]
        pred, rec = self._forward(past)
        return torch.sqrt(F.mse_loss(pred, x[:, -1])) + torch.sqrt(F.mse_loss(rec, past))

    def train_step(self, x, epoch):
        loss = self._loss(x)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

    @torch.no_grad()
    def val_loss(self, x):
        return self._loss(x).item()

    @torch.no_grad()
    def score(self, x):
        pred, _ = self._forward(x[:, :-1])
        _, rec = self._forward(x[:, 1:])
        actual = x[:, -1]
        return ((pred - actual).abs() + self.gamma * (rec[:, -1] - actual).abs()).mean(-1)


# =========================================================================== MAD-GAN
def _trunc_normal_(t: torch.Tensor, std: float = 1.0):
    """tf.truncated_normal_initializer() (mean 0, stddev 1, cut at 2 std)."""
    return nn.init.trunc_normal_(t, 0.0, std, -2 * std, 2 * std)


class MADGAN(nn.Module):
    """MAD-GAN (Li et al., ICANN 2019), repository settings (settings/kdd99.txt; swat.txt is not in
    the repository): window 30, latent 15 with z ~ N(0, 1) per step, generator LSTM 100 (gate bias
    1.0) -> linear -> tanh, discriminator LSTM 100 -> linear -> per-step sigmoid, both output layers
    truncated-normal initialised; D: plain SGD lr 0.1, G: Adam (TF defaults); batch 500, D rounds 1,
    G rounds 3 (fresh z each), 100 epochs; non-saturating GAN losses averaged over time steps.
    Score (AD.py): discriminator only, anomaly = low D output, here 1 - D(x)_t at the window's last
    step (the repository averages overlapping windows, which uses future minutes).
    Deviations: no PCA (the repository keeps 6 principal components of the 34 KDD features; this
    dataset has 7 sensors), [-1, 1] from the train min-max instead of division by the column max;
    the repository's batch loop `range(0, n_batches - 4, 4)` would run no step with fewer than
    5 batches, so every batch does 1 D step and 3 G steps."""
    name, window, batch_size, fixed_epochs = "mad_gan", 30, 500, 100

    def __init__(self, W: int, D: int, hid: int = 100, latent: int = 15, lr_d: float = 0.1):
        super().__init__()
        self.W, self.latent = W, latent
        self.g_lstm = nn.LSTM(latent, hid, batch_first=True)
        self.g_out = nn.Linear(hid, D)
        self.d_lstm = nn.LSTM(D, hid, batch_first=True)
        self.d_out = nn.Linear(hid, 1)
        for lin in (self.g_out, self.d_out):
            _trunc_normal_(lin.weight)
            _trunc_normal_(lin.bias)
        with torch.no_grad():                               # bias_start=1.0 of the modified LSTM cell
            self.g_lstm.bias_ih_l0.fill_(1.0)
            self.g_lstm.bias_hh_l0.zero_()
        self.g_params = list(self.g_lstm.parameters()) + list(self.g_out.parameters())
        self.d_params = list(self.d_lstm.parameters()) + list(self.d_out.parameters())
        self.opt_d = torch.optim.SGD(self.d_params, lr=lr_d)
        self.opt_g = torch.optim.Adam(self.g_params)

    def generate(self, z):
        return torch.tanh(self.g_out(self.g_lstm(z)[0]))

    def d_logits(self, x):                                  # (B, W)
        return self.d_out(self.d_lstm(x)[0]).squeeze(-1)

    def _z(self, n, device):
        return torch.randn(n, self.W, self.latent, device=device)

    def _d_loss(self, x, z):
        real, fake = self.d_logits(x), self.d_logits(self.generate(z).detach())
        return (F.binary_cross_entropy_with_logits(real, torch.ones_like(real))
                + F.binary_cross_entropy_with_logits(fake, torch.zeros_like(fake)))

    def train_step(self, x, epoch):
        x = 2 * x - 1
        loss_d = self._d_loss(x, self._z(len(x), x.device))
        self.opt_d.zero_grad()
        loss_d.backward()
        self.opt_d.step()
        for _ in range(3):
            fake = self.d_logits(self.generate(self._z(len(x), x.device)))
            loss_g = F.binary_cross_entropy_with_logits(fake, torch.ones_like(fake))
            self.opt_g.zero_grad()
            loss_g.backward()
            self.opt_g.step()

    @torch.no_grad()
    def val_loss(self, x):
        return self._d_loss(2 * x - 1, self._z(len(x), x.device)).item()

    @torch.no_grad()
    def score(self, x):
        return 1.0 - torch.sigmoid(self.d_logits(2 * x - 1))[:, -1]


# =========================================================================== TadGAN
class _TadEncoder(nn.Module):
    def __init__(self, W, D, latent, lstm_units=100):
        super().__init__()
        self.lstm = nn.LSTM(D, lstm_units, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(W * 2 * lstm_units, latent)

    def forward(self, x):
        return self.fc(self.lstm(x)[0].flatten(1))


class _TadGenerator(nn.Module):
    def __init__(self, W, D, latent, units=64, dropout=0.2):
        super().__init__()
        self.half = W // 2
        self.fc = nn.Linear(latent, self.half)
        self.lstm1 = nn.LSTM(1, units, batch_first=True, bidirectional=True)
        self.lstm2 = nn.LSTM(2 * units, units, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)                     # Keras LSTM(dropout=0.2) acts on the inputs
        self.out = nn.Linear(2 * units, D)

    def forward(self, z):
        h = self.fc(z).unsqueeze(-1)                        # (B, W/2, 1)
        h = self.lstm1(self.drop(h))[0].repeat_interleave(2, dim=1)   # UpSampling1D(2)
        h = self.lstm2(self.drop(h))[0]
        return torch.tanh(self.out(h))


class _TadCriticX(nn.Module):
    def __init__(self, W, D, filters=64, k=5):
        super().__init__()
        layers, c = [], D
        for _ in range(4):
            layers += [nn.Conv1d(c, filters, k), nn.LeakyReLU(0.2), nn.Dropout(0.25)]
            c = filters
        self.conv = nn.Sequential(*layers)
        self.fc = nn.Linear(filters * (W - 4 * (k - 1)), 1)

    def forward(self, x):
        return self.fc(self.conv(x.transpose(1, 2)).flatten(1)).squeeze(-1)


class _TadCriticZ(nn.Module):
    def __init__(self, latent, units=20):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent, units), nn.LeakyReLU(0.2), nn.Dropout(0.2),
                                 nn.Linear(units, units), nn.LeakyReLU(0.2), nn.Dropout(0.2),
                                 nn.Linear(units, 1))

    def forward(self, z):
        return self.net(z).squeeze(-1)


def _gradient_penalty(critic, real, fake):
    a = torch.rand(real.size(0), *([1] * (real.dim() - 1)), device=real.device)
    inter = (a * real + (1 - a) * fake).requires_grad_(True)
    g, = torch.autograd.grad(critic(inter).sum(), inter, create_graph=True)
    return ((g.flatten(1).norm(dim=1) - 1) ** 2).mean()


def _dtw_trailing(a, b):
    """DTW distance between the trailing windows a, b (B, L, D); point cost = Euclidean distance."""
    cost = torch.cdist(a, b)                                # (B, L, L)
    B, L, _ = cost.shape
    acc = torch.full((B, L + 1, L + 1), float("inf"), device=a.device)
    acc[:, 0, 0] = 0.0
    for i in range(1, L + 1):
        for j in range(1, L + 1):
            prev = torch.minimum(torch.minimum(acc[:, i - 1, j], acc[:, i, j - 1]), acc[:, i - 1, j - 1])
            acc[:, i, j] = cost[:, i - 1, j - 1] + prev
    return acc[:, L, L]


class TadGAN(nn.Module):
    """TadGAN (Geiger et al., IEEE BigData 2020), Orion primitive + verified pipeline: window 100,
    inputs min-max to [-1, 1], latent 20 (z ~ N(0, 1)); encoder BiLSTM 100 -> flatten -> dense 20;
    generator dense W/2 -> BiLSTM 64 (dropout 0.2) -> UpSampling1D(2) -> BiLSTM 64 -> dense -> tanh;
    critic_x 4 x [Conv1D 64 k5, LeakyReLU 0.2, Dropout 0.25] -> dense 1; critic_z 2 x [dense 20,
    LeakyReLU 0.2, Dropout 0.2] -> dense 1. Wasserstein losses with gradient penalty 10, cycle
    (reconstruction) MSE weight 10; Adam lr 5e-4; batch 64, 5 critic steps per encoder-generator
    step (which reuses the last critic batch and z); 35 epochs.
    Score (score_anomalies, pipeline values): reconstruction error 'dtw' over 2 * (10 // 2) + 1 = 11
    points, critic_x of the real window; critic -> |c - mean of its inter-quartile values| / std + 1,
    reconstruction -> z-score clipped at 0, + 1; final = product ('mult').
    Deviations: multivariate target (all 7 sensors are reconstructed; Orion's pipeline reconstructs
    channel 0, the paper says the procedure holds for M > 1); the score is causal: DTW over the
    trailing 11 points of the window ending at t, critic of that window, statistics of both from the
    validation minutes (Orion takes them from the scored series itself, with centred smoothing and a
    KDE over overlapping windows, which use future minutes); Orion drops the remainder of
    N // 320 samples per epoch, which here (~288 train windows) would leave no step, so each
    minibatch uses as many 64-sample critic batches as it holds (at most 5); float32."""
    name, window, batch_size, fixed_epochs = "tadgan", 100, 320, 35
    postprocess_scores = True

    def __init__(self, W: int, D: int, latent: int = 20, lr: float = 5e-4, n_critic: int = 5,
                 critic_batch: int = 64, gp: float = 10.0, w_rec: float = 10.0, score_window: int = 10):
        super().__init__()
        self.W, self.latent, self.n_critic, self.cb, self.gp, self.w_rec = W, latent, n_critic, critic_batch, gp, w_rec
        self.L_dtw = 2 * (score_window // 2) + 1
        self.encoder = _TadEncoder(W, D, latent)
        self.generator = _TadGenerator(W, D, latent)
        self.critic_x = _TadCriticX(W, D)
        self.critic_z = _TadCriticZ(latent)
        self.opt_cx = torch.optim.Adam(self.critic_x.parameters(), lr=lr)
        self.opt_cz = torch.optim.Adam(self.critic_z.parameters(), lr=lr)
        self.opt_eg = torch.optim.Adam(list(self.encoder.parameters()) + list(self.generator.parameters()), lr=lr)

    def train_step(self, x, epoch):
        x = 2 * x - 1
        chunks = [x[i:i + self.cb] for i in range(0, len(x), self.cb)][:self.n_critic]
        chunks = [c for c in chunks if len(c) == self.cb] or chunks[:1]
        for xb in chunks:
            z = torch.randn(len(xb), self.latent, device=x.device)
            # critic_x: real = window, fake = G(z)
            fake = self.generator(z).detach()
            loss = (-self.critic_x(xb).mean() + self.critic_x(fake).mean()
                    + self.gp * _gradient_penalty(self.critic_x, xb, fake))
            self.opt_cx.zero_grad()
            loss.backward()
            self.opt_cx.step()
            # critic_z: real = z, fake = E(x)
            ez = self.encoder(xb).detach()
            loss = (-self.critic_z(z).mean() + self.critic_z(ez).mean()
                    + self.gp * _gradient_penalty(self.critic_z, z, ez))
            self.opt_cz.zero_grad()
            loss.backward()
            self.opt_cz.step()
        # encoder-generator on the last critic batch and z, critics frozen
        loss = (-self.critic_x(self.generator(z)).mean() - self.critic_z(self.encoder(xb)).mean()
                + self.w_rec * F.mse_loss(self.generator(self.encoder(xb)), xb))
        self.opt_eg.zero_grad()
        loss.backward()
        self.opt_eg.step()

    @torch.no_grad()
    def val_loss(self, x):
        x = 2 * x - 1
        return F.mse_loss(self.generator(self.encoder(x)), x).item()

    @torch.no_grad()
    def score(self, x):
        """(n, 2): trailing DTW reconstruction error and critic_x value; see postprocess."""
        x = 2 * x - 1
        rec = self.generator(self.encoder(x))
        dtw = _dtw_trailing(x[:, -self.L_dtw:], rec[:, -self.L_dtw:])
        return torch.stack([dtw, self.critic_x(x)], dim=1)

    @staticmethod
    def postprocess(out: np.ndarray, val: np.ndarray) -> np.ndarray:
        rec, crit = out[:, 0], out[:, 1]
        cv = crit[val]
        lo, hi = np.percentile(cv, [25, 75])
        c_score = np.abs(crit - cv[(cv >= lo) & (cv <= hi)].mean()) / max(cv.std(), 1e-12) + 1
        r_score = np.clip((rec - rec[val].mean()) / max(rec[val].std(), 1e-12), 0, None) + 1
        return c_score * r_score


class LSTMED(nn.Module):
    """LSTM encoder-decoder health indicator (Malhotra et al., 2016), following DeepADoTS LSTMED:
    1-layer LSTM encoder and decoder (hidden 5), the encoder's last state initialises the decoder,
    which reconstructs the window in reverse order (teacher forcing during training, its own output
    at inference), linear hidden -> output; summed MSE, Adam 1e-3, batch 20 (drop_last), 10 epochs,
    window 30. 25 % of the train windows (random) are held out of training; the absolute
    reconstruction-error vectors on them give a Gaussian N(mu, Sigma), score = -log pdf.
    Causal adaptation: DeepADoTS averages the scores of every window covering t; here minute t is
    scored by the error at the last step of the window ending at t (the first step decoded)."""
    name = "lstm_ed"
    batch_size, fixed_epochs, holdout_frac = 20, 10, 0.25

    def __init__(self, W: int, D: int, hidden: int = 5, lr: float = 1e-3):
        super().__init__()
        self.encoder = nn.LSTM(D, hidden, batch_first=True)
        self.decoder = nn.LSTM(D, hidden, batch_first=True)
        self.hidden2output = nn.Linear(hidden, D)
        self.opt = torch.optim.Adam(self.parameters(), lr=lr)
        self.mean = self.cov = None

    def forward(self, x):
        _, h = self.encoder(x)
        out = torch.zeros_like(x)
        for i in reversed(range(x.shape[1])):
            out[:, i] = self.hidden2output(h[0][0])
            step = x[:, i] if self.training else out[:, i]
            _, h = self.decoder(step.unsqueeze(1), h)
        return out

    def train_step(self, x, epoch):
        if len(x) < self.batch_size:                        # drop_last=True in DeepADoTS
            return
        loss = F.mse_loss(self(x), x, reduction="sum")
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

    @torch.no_grad()
    def val_loss(self, x):
        return float(F.mse_loss(self(x), x).item())

    @torch.no_grad()
    def fit_gaussian(self, x_hold):
        self.eval()
        err = (self(x_hold) - x_hold).abs().reshape(-1, x_hold.shape[-1]).cpu().numpy()
        self.mean, self.cov = err.mean(0), np.cov(err, rowvar=False)

    @torch.no_grad()
    def score(self, x):
        err = (self(x)[:, -1] - x[:, -1]).abs().cpu().numpy()
        s = -multivariate_normal(self.mean, self.cov, allow_singular=True).logpdf(err)
        return torch.as_tensor(np.atleast_1d(s))
