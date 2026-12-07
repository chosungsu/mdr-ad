"""MDRAD v2 (structure proposal "MDRAD v2 구조 제안", 2026-12-07): scores split by time scale.

  M1 slow path  60-min window of 10-min patches, channel patch encoder + correlation GAT + K prototypes
                (two stages: reconstruction only -> K-means prototypes -> reconstruction + entropy).
                Window score = mean of the group-wise ranks of the prototype distance and the window
                reconstruction error (channel means).
  M2 fast path  the 5-min MDRAD deep branch without memory, without backward / distillation heads and
                without the discriminator (VAE reconstruction + forward forecast, MGDA), and the
                group-wise LOF (20 neighbours, one point per minute). Fast score = mean of the two ranks.
  M3            calibration set = cross-fitted training span + validation-normal minutes. The training
                span (training segment after the 30-min restart transient) of every key is cut into 4
                time blocks; block b is left out of all keys at once, the models are refitted and score
                block b. Ranks of each component and the alert threshold use this set, per group.
                Fused = alpha * slow rank + (1 - alpha) * fast rank, alpha = 0.5 fixed before evaluation.
The models that score validation / evaluation minutes are trained on the whole training segment.
Isolation Forest is not part of the fast path (variant V6 only).

Methods written to scores.npz (research-plan numbering of the v2 ablations):
  mdrad_a0.5            V0  full MDRAD v2
  mdrad_a1              V2  slow path only, cross-fitted calibration (also the health indicator)
  mdrad_a0              V3  fast path only
  mdrad_valcal_a1       V1  slow path only, validation-only calibration
  mdrad_valcal_a0.5     V4  no cross-fitting (validation-only ranks and threshold)
  mdrad_joint_a0.5      V5  both paths above the same quantile (min of the two ranks)
  mdrad_if_a0.5         V6  Isolation Forest added to the fast path
  mdrad_prod_a0.5       V11 prototype distance x reconstruction error (MEMTO-style product)
  mdrad_a0.25 / a0.75   V12 alpha sensitivity
  mdrad_rank_global_a0.5  V12 one rank over both groups
  mdrad_presmooth_a0.5  ranks of 3-min smoothed components (step 6 as written; the pre-check ranked raw)
V7 (no prototype memory) and V8 (window / patch) are separate runs (--slow-use-memory, --slow-window,
--slow-patch). `_calib` (bool per scoring time) and `_calib_methods` tell the evaluation which methods
are thresholded on the calibration set instead of the validation-normal minutes.
"""
from __future__ import annotations

import copy
import dataclasses
import os

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from torch.utils.data import DataLoader, TensorDataset

from data.dataset import AnchorDataset, all_anchors, train_anchors, val_anchors, windows
from data.preprocess import SEG_TRAIN, SEG_VAL, PumpData
from model.heads import Discriminator
from model.mdrad import MDRAD
from model.slow_path import SlowPath
from scoring.scorer import DeepScorer, anchor_outputs, causal_moving_average, normal_val_mask, scoring_times
from training.trainer import train_mdrad


# ---------------------------------------------------------------- cross-fitting blocks
def crossfit_blocks(data: PumpData, n_blocks: int, skip_first: int) -> np.ndarray:
    """Block id (0..n_blocks-1) of every training-span minute (training segment after the restart
    transient), cut per key into n_blocks contiguous blocks; -1 elsewhere."""
    block = np.full(len(data.run), -1, dtype=int)
    for s, e in data.run_bounds.values():
        idx = np.where(data.seg[s:e] == SEG_TRAIN)[0]
        idx = idx[idx >= skip_first] + s
        for b, part in enumerate(np.array_split(idx, n_blocks)):
            block[part] = b
    return block


# ---------------------------------------------------------------- M1 slow path
def slow_anchors(data: PumpData, L: int) -> np.ndarray:
    out = []
    for s, e in data.run_bounds.values():
        out.extend(range(s + L - 1, e))
    return np.asarray(out, dtype=int)


def slow_train_anchors(data: PumpData, L: int, held: np.ndarray) -> np.ndarray:
    a = slow_anchors(data, L)
    idx = a[:, None] + np.arange(-L + 1, 1)[None, :]
    ok = (data.seg[idx] == SEG_TRAIN).all(1) & ~held[idx].any(1)
    return a[ok]


def _epochs(model, loader, opt, loss_fn, val_x, cfg, device, log, name):
    best = {"val": float("inf"), "epoch": 0, "state": None}
    for ep in range(1, cfg.epochs + 1):
        model.train()
        for (xb,) in loader:
            loss = loss_fn(model(xb.to(device)))
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = float(model(val_x.to(device))["rec"].mean())
        if val < best["val"]:
            best.update(val=val, epoch=ep, state=copy.deepcopy(model.state_dict()))
        elif ep - best["epoch"] >= cfg.patience:
            break
    model.load_state_dict(best["state"])
    log(f"    {name}: best epoch {best['epoch']}, val rec {best['val']:.4f}")
    return best


def train_slow(model: SlowPath, x_tr: np.ndarray, x_va: np.ndarray, cfg, device, seed: int, log=print) -> dict:
    loader = DataLoader(TensorDataset(torch.from_numpy(x_tr)), batch_size=cfg.batch_size, shuffle=True,
                        drop_last=len(x_tr) > cfg.batch_size)
    val_x = torch.from_numpy(x_va)
    info = {}
    # stage 1: reconstruction only
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr_g)
    info["stage1"] = _epochs(model, loader, opt, lambda o: o["rec"].mean(), val_x, cfg, device, log, "slow stage 1")
    if model.memory is not None:
        # prototypes = K-means centres of the training channel tokens (MEMTO)
        model.eval()
        with torch.no_grad():
            g = torch.cat([model.encode(xb.to(device)) for (xb,) in
                           DataLoader(TensorDataset(torch.from_numpy(x_tr)), batch_size=256)]).flatten(0, 1)
        km = KMeans(model.memory.M.shape[0], n_init=10, random_state=seed).fit(g.cpu().numpy())
        model.memory.init_from(torch.from_numpy(km.cluster_centers_).float())
        # stage 2: reconstruction + entropy of the prototype read-out
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr_g)
        info["stage2"] = _epochs(model, loader, opt, lambda o: o["rec"].mean() + cfg.beta_ent * o["ent"],
                                 val_x, cfg, device, log, "slow stage 2")
    return {k: {"epoch": v["epoch"], "val": v["val"]} for k, v in info.items()}


@torch.no_grad()
def slow_outputs(model: SlowPath, xbar, anchors, L, device) -> dict:
    model.eval()
    proto, rec = [], []
    for i in range(0, len(anchors), 256):
        o = model(torch.from_numpy(windows(xbar, anchors[i:i + 256], L)).to(device))
        proto.append(o["proto"].cpu().numpy())
        rec.append(o["rec"].cpu().numpy())
    return {"proto": np.concatenate(proto), "rec": np.concatenate(rec)}


# ---------------------------------------------------------------- M2 fast path
def fast_cfg(cfg):
    """The v1 deep branch without memory, backward / distillation heads and adversarial loss."""
    return dataclasses.replace(cfg, use_memory=False, use_distill=False, use_bwd=False, lambda_adv=0.0)


def build_fast(cfg, D, adj):
    c = fast_cfg(cfg)
    adj_t = None if adj is None else torch.from_numpy(adj)
    return MDRAD(T=c.window, D=D, hidden=c.hidden, attn_heads=c.attn_heads, adj=adj_t,
                 mem_slots=c.mem_slots, mem_temperature=c.mem_temperature, vae_latent=c.vae_latent,
                 head_hidden=c.head_hidden, dropout=c.dropout, temporal_gat=c.temporal_gat,
                 temporal_gat_width=c.temporal_gat_width, use_memory=False, use_gat=c.use_gat,
                 use_spatial_gat=c.use_spatial_gat)


def fit_lof(xbar, data, mask, k):
    return {int(g): LocalOutlierFactor(n_neighbors=k, novelty=True).fit(xbar[mask & (data.group == g)])
            for g in np.unique(data.group)}


def score_lof(models, xbar, data, times):
    out = np.empty(len(times))
    grp = data.group[times]
    for g, m in models.items():
        out[grp == g] = -m.score_samples(xbar[times[grp == g]])
    return out


# ---------------------------------------------------------------- one fit (full model or one fold)
def fit_and_score(cfg, data, xbar, adj, device, seed, times, held, log=print, tag="full"):
    """Train every component with the minutes in `held` left out; raw component scores at `times`."""
    T, L = cfg.window, cfg.slow_window
    out, info = {}, {}
    # M1
    a_tr = slow_train_anchors(data, L, held)
    a_va = slow_anchors(data, L)
    a_va = a_va[data.seg[a_va] == SEG_VAL]
    slow = SlowPath(D=data.n_channels, L=L, P=cfg.slow_patch, hidden=cfg.hidden, heads=cfg.attn_heads,
                    adj=None if adj is None else torch.from_numpy(adj), mem_slots=cfg.slow_mem_slots,
                    mem_temperature=cfg.mem_temperature, use_memory=cfg.slow_use_memory,
                    dropout=cfg.dropout).to(device)
    log(f"  [{tag}] slow path: {len(a_tr)} training windows of {L} min")
    info["slow"] = train_slow(slow, windows(xbar, a_tr, L), windows(xbar, a_va, L), cfg, device, seed, log)
    a_all = slow_anchors(data, L)
    so = slow_outputs(slow, xbar, a_all, L, device)
    pos = {int(t): i for i, t in enumerate(a_all)}
    idx = np.array([pos.get(int(t), -1) for t in times])
    ok = idx >= 0
    for k in ("proto", "rec"):
        v = np.full((len(times), data.n_channels), np.nan)
        v[ok] = so[k][idx[ok]]
        out["slow_" + k + "_ch"] = v
        out["slow_" + k] = v.mean(1)
    # M2 deep
    fc = fast_cfg(cfg)
    tr_a = train_anchors(data, T)
    sup = tr_a[:, None] + np.arange(-T, 2)[None, :]
    tr_a = tr_a[~held[sup].any(1)]
    va_a = val_anchors(data, T)
    fast = build_fast(cfg, data.n_channels, adj).to(device)
    disc = Discriminator(T, data.n_channels).to(device)
    log(f"  [{tag}] fast path: {len(tr_a)} training windows of {T} min")
    tl = DataLoader(AnchorDataset(data, xbar, tr_a, T), batch_size=cfg.batch_size, shuffle=True,
                    drop_last=len(tr_a) > cfg.batch_size)
    vl = DataLoader(AnchorDataset(data, xbar, va_a, T), batch_size=256)
    ti = train_mdrad(fast, disc, tl, vl, fc, device, log=lambda s: None)
    log(f"    fast deep: best epoch {ti['best_epoch']}, val {ti['best_val']:.4f}")
    info["fast"] = {"epoch": ti["best_epoch"], "val": ti["best_val"]}
    all_a = all_anchors(data, T)
    normal = lambda t: normal_val_mask(t, data, cfg.normal_exclude_last, cfg.normal_exclude_first)
    t_deep, s_deep, _, _ = DeepScorer(cfg.deep_scale, ("rec", "fwd"), normal).fit_transform(
        data, xbar, T, anchor_outputs(fast, data, xbar, all_a, T, device), all_a)
    assert np.array_equal(t_deep, times)
    out["deep"] = s_deep
    # M2 LOF (and Isolation Forest for V6), fitted on the training segment minus the held block
    fit_mask = (data.seg == SEG_TRAIN) & ~held
    out["lof"] = score_lof(fit_lof(xbar, data, fit_mask, cfg.lof_neighbors), xbar, data, times)
    w_tr = windows(xbar, tr_a, T).reshape(len(tr_a), -1)
    iso = IsolationForest(n_estimators=cfg.if_trees, max_samples=min(cfg.if_max_samples, len(w_tr)),
                          random_state=seed).fit(w_tr)
    out["iforest"] = -iso.score_samples(windows(xbar, times, T).reshape(len(times), -1))
    models = {"slow": slow.state_dict(), "fast": fast.state_dict()}
    return out, info, models


# ---------------------------------------------------------------- M3 ranks and fusion
def ref_rank(score, times, data, ref, by_group=True):
    """Empirical CDF of the score among the reference minutes of the same group (0 where undefined)."""
    grp = data.group[times] if by_group else np.zeros(len(times), dtype=int)
    out = np.zeros(len(score))
    ok = np.isfinite(score)
    for g in np.unique(grp):
        r = np.sort(score[ref & ok & (grp == g)])
        m = (grp == g) & ok
        out[m] = np.searchsorted(r, score[m], side="right") / len(r)
    return out


def compose(A, times, data, ref, alpha, by_group=True, slow_mode="rank", fast_parts=("deep", "lof"),
            join="mean", pre_smooth=0):
    """Fused score of one variant from the raw component scores A."""
    if pre_smooth:
        run = data.run[times]
        A = {k: (np.where(np.isfinite(v), causal_moving_average(np.nan_to_num(v), run, pre_smooth), np.nan)
                 if v.ndim == 1 else v) for k, v in A.items()}
    R = lambda s: ref_rank(s, times, data, ref, by_group)
    valid = np.isfinite(A["slow_rec"])
    if slow_mode == "product":
        slow_raw = A["slow_proto"] * A["slow_rec"]
    elif slow_mode == "rec" or not np.isfinite(A["slow_proto"]).any() or np.nanmax(A["slow_proto"]) == 0:
        slow_raw = A["slow_rec"]                                  # no memory (V7)
    else:
        slow_raw = np.where(valid, 0.5 * (R(A["slow_proto"]) + R(A["slow_rec"])), np.nan)
    slow = R(slow_raw)
    fast = R(np.mean([R(A[p]) for p in fast_parts], axis=0))
    if join == "min":                                             # V5: both above the same quantile
        return np.minimum(slow, fast), slow, fast
    return alpha * slow + (1 - alpha) * fast, slow, fast


def mdrad_v2_scores(seed, cfg, data, xbar, adj, device, out_dir, log=print):
    """Returns (times, candidates, aux arrays incl. _calib / _calib_methods, train info)."""
    T = cfg.window
    times, _ = scoring_times(data, T)
    tag = "-".join(f"{round(r * 100)}" for r in cfg.split)
    cache = os.path.join(cfg.ckpt_dir, f"mdrad_v2_split{tag}_seed{seed}.npz")
    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    block = crossfit_blocks(data, cfg.crossfit_blocks, cfg.normal_exclude_first)
    keys = ("slow_proto", "slow_rec", "deep", "lof", "iforest")
    if (cfg.eval_only or cfg.reuse_ckpt) and os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        full = {k: z["full_" + k] for k in keys + ("slow_rec_ch",)}
        cf = {k: z["cf_" + k] for k in keys}
        info = z["info"].item()
    else:
        no_held = np.zeros(len(data.run), dtype=bool)
        full, info_full, models = fit_and_score(cfg, data, xbar, adj, device, seed, times, no_held, log, "full")
        info = {"full": info_full}
        cf = {k: full[k].copy() for k in keys}
        b_t = block[times]
        for b in range(cfg.crossfit_blocks):
            held = block == b
            fold, info[f"fold{b}"], _ = fit_and_score(cfg, data, xbar, adj, device, seed, times, held, log,
                                                      f"fold {b + 1}/{cfg.crossfit_blocks}")
            for k in keys:
                cf[k][b_t == b] = fold[k][b_t == b]
        np.savez(cache, info=np.array(info, dtype=object), **{"full_" + k: full[k] for k in keys + ("slow_rec_ch",)},
                 **{"cf_" + k: cf[k] for k in keys})
        torch.save(models, cache.replace(".npz", ".pt"))
    # calibration sets
    val = normal_val_mask(times, data, cfg.normal_exclude_last, cfg.normal_exclude_first)
    calib_cf = (block[times] >= 0) & np.isfinite(cf["slow_rec"])
    ref_cf, ref_val = val | calib_cf, val
    # component scores per minute: cross-fitted on the training span, full model elsewhere
    A = {k: np.where(block[times] >= 0, cf[k], full[k]) for k in keys}
    a = cfg.alpha
    C, aux = {}, {}
    for al in cfg.alpha_sweep:
        C[f"mdrad_a{al:g}"], s_slow, s_fast = compose(A, times, data, ref_cf, al)
    _, aux["aux_slow_rank"], aux["aux_fast_rank"] = compose(A, times, data, ref_cf, a)
    C["mdrad_valcal_a1"] = compose(A, times, data, ref_val, 1.0)[0]
    C[f"mdrad_valcal_a{a:g}"] = compose(A, times, data, ref_val, a)[0]
    C[f"mdrad_joint_a{a:g}"] = compose(A, times, data, ref_cf, a, join="min")[0]
    C[f"mdrad_if_a{a:g}"] = compose(A, times, data, ref_cf, a, fast_parts=("deep", "lof", "iforest"))[0]
    if cfg.slow_use_memory:
        C[f"mdrad_prod_a{a:g}"] = compose(A, times, data, ref_cf, a, slow_mode="product")[0]
    C[f"mdrad_rank_global_a{a:g}"] = compose(A, times, data, ref_cf, a, by_group=False)[0]
    C[f"mdrad_presmooth_a{a:g}"] = compose(A, times, data, ref_cf, a, pre_smooth=cfg.smooth)[0]
    calib_methods = [m for m in C if "valcal" not in m]
    aux.update({f"aux_{k}": A[k] for k in keys})
    aux["aux_slow_rec_ch"] = full["slow_rec_ch"]
    aux["_calib"] = calib_cf
    aux["_calib_methods"] = np.array(calib_methods)
    return times, C, aux, info
