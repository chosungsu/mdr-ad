"""Deep comparison models: registry, windows, training loop and scoring.

  official_ports.py  MAD-GAN, TadGAN (official repos),
                     MTAD-GAT (ML4ITS re-implementation; no official code exists)
                     LSTM-ED (DeepADoTS implementation; no official code exists)
  paper_models.py    MGADN, MemAAE (no public code; from the papers)

All models
  * see the group-wise scaled data x_bar, min-max scaled with the train minimum / maximum;
  * train on windows that end in the train segment and lie inside one run (no padding),
    validate on windows that end in the validation segment;
  * GANs (`fixed_epochs`) train exactly the repository's epoch count and keep the last state;
    the others train at least the repository's epoch count (`min_epochs`), then stop when the
    validation loss has not improved for `patience` epochs (at most `epochs`), keeping the best
    validation state;
  * score minute t from the window ending at t (W + 1 steps for forecasters), larger = more anomalous.
"""
from __future__ import annotations

import copy

import numpy as np
import torch

from baselines.official_ports import LSTMED, MADGAN, MTADGAT, TadGAN
from baselines.paper_models import MGADN, MemAAE
from data.preprocess import SEG_TRAIN, SEG_VAL, PumpData

MODELS = {m.name: m for m in (MADGAN, TadGAN, MTADGAT, MGADN, MemAAE, LSTMED)}
# window length per model: repository / paper value (MGADN 5 and MemAAE 32 from their papers)
WINDOW = {"mad_gan": 30, "tadgan": 100, "mtad_gat": 100, "mgadn": 5, "memaae": 32, "lstm_ed": 30}
CODE_SOURCE = {"mad_gan": "official (LiDan456/MAD-GANs)", "tadgan": "official (sintel-dev/Orion)",
               "mtad_gat": "unofficial, widely used (ML4ITS/mtad-gat-pytorch)",
               "mgadn": "no public code (paper)", "memaae": "no public code (paper)",
               "lstm_ed": "no official code; DeepADoTS (KDD-OpenSource) implementation"}


def model_window(name: str, W: int | None = None) -> int:
    return WINDOW[name]


def windows_ending_at(x: np.ndarray, data: PumpData, times: np.ndarray, L: int) -> np.ndarray:
    """(n, L, D) windows ending at each t; steps before the run start repeat the first row (this only
    happens for minutes inside the train segment, never for validation or test scores)."""
    starts = np.array([data.run_bounds[int(r)][0] for r in data.run[times]])
    idx = times[:, None] + np.arange(-L + 1, 1)[None, :]
    idx = np.maximum(idx, starts[:, None])
    return x[idx].astype(np.float32)


def train_val_times(data: PumpData, L: int) -> tuple[np.ndarray, np.ndarray]:
    tr, va = [], []
    for s, e in data.run_bounds.values():
        for t in range(s + L - 1, e):
            if data.seg[t] == SEG_TRAIN:                   # train is a prefix, so the window is too
                tr.append(t)
            elif data.seg[t] == SEG_VAL:
                va.append(t)
    return np.asarray(tr), np.asarray(va)


def _minmax(xbar: np.ndarray, data: PumpData):
    tr = xbar[data.seg == SEG_TRAIN]
    lo, hi = tr.min(0), tr.max(0)
    return lo, np.maximum(hi - lo, 1e-8)


def train_deep_baseline(name: str, xbar: np.ndarray, data: PumpData, W: int | None, seed: int, device,
                        epochs: int = 100, patience: int = 10, log=print):
    torch.manual_seed(seed)
    np.random.seed(seed)
    cls = MODELS[name]
    W = model_window(name)
    L = W + getattr(cls, "extra_steps", 0)
    lo, rng = _minmax(xbar, data)
    x = (xbar - lo) / rng
    tr_t, va_t = train_val_times(data, L)
    Xtr = torch.from_numpy(windows_ending_at(x, data, tr_t, L)).to(device)
    hold = getattr(cls, "holdout_frac", 0)
    if hold:                                                # LSTM-ED: train windows kept for the error Gaussian
        perm0 = torch.randperm(len(Xtr), device=device)
        n_h = int(hold * len(Xtr))
        Xhold, Xtr = Xtr[perm0[-n_h:]], Xtr[perm0[:-n_h]]
    Xva = torch.from_numpy(windows_ending_at(x, data, va_t, L)).to(device)
    model = cls(W, data.n_channels).to(device)
    model.mm_lo, model.mm_rng = lo, rng
    bs = getattr(cls, "batch_size", 64)
    min_ep = getattr(cls, "min_epochs", 1)
    pat = getattr(cls, "patience", patience)
    fixed = getattr(cls, "fixed_epochs", None)
    n_ep = fixed or max(epochs, min_ep)
    best, best_ep, best_state = float("inf"), 0, None
    for ep in range(1, n_ep + 1):
        model.train()
        perm = torch.randperm(len(Xtr), device=device)
        for i in range(0, len(Xtr), bs):
            b = perm[i:i + bs]
            if len(b) > 1:
                model.train_step(Xtr[b], ep)
        if hasattr(model, "epoch_end"):
            model.epoch_end(ep)
        model.eval()
        v = float(np.mean([model.val_loss(Xva[i:i + 256]) for i in range(0, len(Xva), 256)]))
        if fixed:                                           # GAN: keep the last state
            best, best_ep = v, ep
        elif v < best:
            best, best_ep, best_state = v, ep, copy.deepcopy(model.state_dict())
        elif ep >= min_ep and ep - best_ep >= pat:
            break
    if not fixed:
        model.load_state_dict(best_state)
    if hold:
        model.fit_gaussian(Xhold)
    log(f"  [{name}] window={W} train windows={len(tr_t)} epochs run={ep} best epoch={best_ep} val={best:.4f}")
    return model, {"best_epoch": best_ep, "epochs_run": ep, "best_val": best, "train_windows": len(tr_t)}


@torch.no_grad()
def score_deep_baseline(model, xbar, data, times, W=None, device="cpu", batch_size: int = 256,
                        seed: int = 0) -> np.ndarray:
    model.eval()
    torch.manual_seed(seed)
    W = model_window(model.name)
    L = W + getattr(model, "extra_steps", 0)
    x = (xbar - model.mm_lo) / model.mm_rng
    X = torch.from_numpy(windows_ending_at(x, data, times, L))
    out = np.concatenate([model.score(X[i:i + batch_size].to(device)).cpu().numpy()
                          for i in range(0, len(X), batch_size)]).astype(float)
    if getattr(model, "postprocess_scores", False):        # TadGAN: statistics from validation minutes
        out = model.postprocess(out, data.seg[times] == SEG_VAL)
    elif getattr(model, "standardize", False):               # MGADN: median / IQR on validation, max
        val = data.seg[times] == SEG_VAL
        q25, q50, q75 = np.percentile(out[val], [25, 50, 75], axis=0)
        out = ((out - q50) / np.maximum(q75 - q25, 1e-8)).max(1)
    return out
