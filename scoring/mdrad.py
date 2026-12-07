"""MDRAD v3: MDRAD v2 revised after the score-property review of 2026-12-07.

The v2 module (scoring/mdrad_v2.py: cross-fitted calibration, 60-min prototype slow path) was removed;
the helpers this module still needs (fast path, ranks, slow-path anchors) now live here.

What changed against v2 and why
  slow path   the MemAAE implementation (baselines/paper_models.py, window 32, the same checkpoint as
              the comparison model) replaces the v2 slow path. The v2 slow path did not carry the
              property it was built for: its decoder read the encoder output next to the memory
              read-out, so a drifting window was still reconstructed, and it squeezed 60 minutes into one
              vector per channel. (Fallback named in the v2 proposal: "use the MemAAE implementation".)
  fast path   unchanged: v2 deep branch (VAE reconstruction + forward forecast, MGDA, no memory) and
              group-wise LOF (20 neighbours); fast score = rank of the mean of their two ranks.
  calibration no cross-fitting. Ranks and thresholds use the validation-normal minutes only (v2's V4
              was as good at FAR 1 % and better at FAR 5 %; per-block models shifted the score scale).
  fusion      fused = alpha * slow rank + (1 - alpha) * fast rank, group-wise empirical CDF on the
              validation-normal minutes, alpha = 0.5 fixed.
  HI          `mdrad_hi` = slow-path score standardised per group by the validation-normal median and
              IQR (unbounded). Ranks are used for the fusion only; a rank saturates at 1 near the stop
              and makes prognosability meaningless.
  channel     the channel behind an alert = argmax over channels of the slow path's per-channel error
              standardised by its own validation-normal median / IQR (aux_slow_ch_z).

Methods written to scores.npz
  mdrad_a0.5            V0  MDRAD v3 (MemAAE slow path + fast path)
  mdrad_a1 / mdrad_a0   slow path only / fast path only (same ranks)
  mdrad_a0.25 / a0.75   alpha sensitivity
  mdrad_mgadn_a0.5      fast path = MGADN (comparison variant fixed in advance; FAR 5 % behaviour)
  mdrad_own_a0.5 / a1   own patch-wise slow path (model.slow_path.SlowPathPatch) in place of MemAAE
  mdrad_joint_a0.5      both paths above the same quantile (min of the two ranks)
  mdrad_if_a0.5         Isolation Forest added to the fast path
  mdrad_rank_global_a0.5  one rank over both groups
  mdrad_hi              health indicator (unbounded); its threshold = caution level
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

from baselines.deep_models import model_window, score_deep_baseline, train_deep_baseline, windows_ending_at
from data.dataset import AnchorDataset, all_anchors, train_anchors, val_anchors, windows
from data.preprocess import SEG_TRAIN, SEG_VAL, PumpData
from model.heads import Discriminator
from model.mdrad import MDRAD
from model.slow_path import SlowPathPatch
from scoring.scorer import DeepScorer, anchor_outputs, normal_val_mask, scoring_times
from training.trainer import train_mdrad


# ---------------------------------------------------------------- slow-path windows (own slow path variant)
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


@torch.no_grad()
def slow_outputs(model, xbar, anchors, L, device) -> dict:
    model.eval()
    proto, rec = [], []
    for i in range(0, len(anchors), 256):
        o = model(torch.from_numpy(windows(xbar, anchors[i:i + 256], L)).to(device))
        proto.append(o["proto"].cpu().numpy())
        rec.append(o["rec"].cpu().numpy())
    return {"proto": np.concatenate(proto), "rec": np.concatenate(rec)}


# ---------------------------------------------------------------- comparison-model checkpoints
def _deep_model(name, cfg, data, xbar, device, seed, log):
    """The comparison model's checkpoint (trained and saved here if missing, as main.run_seed does)."""
    tag = "-".join(f"{round(r * 100)}" for r in cfg.split)
    os.makedirs(cfg.dl_ckpt_dir, exist_ok=True)
    path = os.path.join(cfg.dl_ckpt_dir, f"{name}_w{model_window(name)}_split{tag}_seed{seed}.pt")
    if os.path.exists(path):
        log(f"  [{name}] checkpoint {path}")
        return torch.load(path, map_location=device, weights_only=False)
    dm, _ = train_deep_baseline(name, xbar, data, cfg.dl_window, seed, device, cfg.dl_epochs, cfg.dl_patience, log)
    torch.save(dm, path)
    return dm


@torch.no_grad()
def memaae_channel_errors(model, xbar, data, times, device, batch_size=256):
    model.eval()
    x = (xbar - model.mm_lo) / model.mm_rng
    X = torch.from_numpy(windows_ending_at(x, data, times, model_window(model.name)))
    return np.concatenate([model.channel_errors(X[i:i + batch_size].to(device)).cpu().numpy()
                           for i in range(0, len(X), batch_size)]).astype(float)


# ---------------------------------------------------------------- own slow path (variant)
def _fit_stage(model, loader, val_x, loss_fn, epochs, patience, device, log, name):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best = {"val": float("inf"), "epoch": 0, "state": None}
    for ep in range(1, epochs + 1):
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
        elif ep - best["epoch"] >= patience:
            break
    model.load_state_dict(best["state"])
    log(f"    {name}: best epoch {best['epoch']} of {ep} run (cap {epochs}), val rec {best['val']:.4f}")
    return {"epoch": best["epoch"], "epochs_run": ep, "val": best["val"]}


def train_own_slow(cfg, data, xbar, adj, device, seed, log):
    torch.manual_seed(seed)
    L = cfg.slow_window
    a_tr = slow_train_anchors(data, L, np.zeros(len(data.run), dtype=bool))
    a_va = slow_anchors(data, L)
    a_va = a_va[data.seg[a_va] == SEG_VAL]
    model = SlowPathPatch(D=data.n_channels, L=L, P=cfg.slow_patch, hidden=cfg.hidden, heads=cfg.attn_heads,
                          adj=None if adj is None else torch.from_numpy(adj), mem_slots=cfg.own_slow_mem_slots,
                          mem_temperature=cfg.mem_temperature, dropout=cfg.dropout).to(device)
    x_tr = windows(xbar, a_tr, L)
    log(f"  [own slow] {len(a_tr)} training windows of {L} min, {len(a_va)} validation windows")
    loader = DataLoader(TensorDataset(torch.from_numpy(x_tr)), batch_size=cfg.batch_size, shuffle=True,
                        drop_last=len(x_tr) > cfg.batch_size)
    val_x = torch.from_numpy(windows(xbar, a_va, L))
    info = {"stage1": _fit_stage(model, loader, val_x, lambda o: o["rec"].mean(), cfg.own_slow_epochs,
                                 cfg.patience, device, log, "own slow stage 1")}
    model.eval()
    with torch.no_grad():
        g = torch.cat([model.encode(xb.to(device)) for (xb,) in
                       DataLoader(TensorDataset(torch.from_numpy(x_tr)), batch_size=256)])
    g = g.reshape(-1, g.shape[-1]).cpu().numpy()
    km = KMeans(cfg.own_slow_mem_slots, n_init=10, random_state=seed).fit(g)
    model.memory.init_from(torch.from_numpy(km.cluster_centers_).float())
    info["stage2"] = _fit_stage(model, loader, val_x, lambda o: o["rec"].mean() + cfg.beta_ent * o["ent"],
                                cfg.own_slow_epochs, cfg.patience, device, log, "own slow stage 2")
    info["train_windows"] = int(len(a_tr))
    return model, info


def own_slow_scores(model, cfg, data, xbar, times, device):
    L = cfg.slow_window
    a_all = slow_anchors(data, L)
    so = slow_outputs(model, xbar, a_all, L, device)
    pos = {int(t): i for i, t in enumerate(a_all)}
    idx = np.array([pos.get(int(t), -1) for t in times])
    ok = idx >= 0
    out = {}
    for k in ("proto", "rec"):
        v = np.full((len(times), data.n_channels), np.nan)
        v[ok] = so[k][idx[ok]]
        out["own_" + k + "_ch"] = v
        out["own_" + k] = v.mean(1)
    return out


# ---------------------------------------------------------------- fast path (full training segment)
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


def train_fast(cfg, data, xbar, adj, device, seed, times, log):
    """Deep branch, group-wise LOF and (variant only) Isolation Forest trained on the whole training
    segment; raw scores at `times`."""
    T = cfg.window
    tr_a, va_a = train_anchors(data, T), val_anchors(data, T)
    fast = build_fast(cfg, data.n_channels, adj).to(device)
    disc = Discriminator(T, data.n_channels).to(device)
    log(f"  [fast] {len(tr_a)} training windows of {T} min")
    tl = DataLoader(AnchorDataset(data, xbar, tr_a, T), batch_size=cfg.batch_size, shuffle=True,
                    drop_last=len(tr_a) > cfg.batch_size)
    vl = DataLoader(AnchorDataset(data, xbar, va_a, T), batch_size=256)
    ti = train_mdrad(fast, disc, tl, vl, fast_cfg(cfg), device, log=lambda s: None)
    log(f"    fast deep: best epoch {ti['best_epoch']}, val {ti['best_val']:.4f}")
    all_a = all_anchors(data, T)
    normal = lambda t: normal_val_mask(t, data, cfg.normal_exclude_last, cfg.normal_exclude_first)
    t_deep, s_deep, _, _ = DeepScorer(cfg.deep_scale, ("rec", "fwd"), normal).fit_transform(
        data, xbar, T, anchor_outputs(fast, data, xbar, all_a, T, device), all_a)
    assert np.array_equal(t_deep, times)
    out = {"deep": s_deep,
           "lof": score_lof(fit_lof(xbar, data, data.seg == SEG_TRAIN, cfg.lof_neighbors), xbar, data, times)}
    w_tr = windows(xbar, tr_a, T).reshape(len(tr_a), -1)
    iso = IsolationForest(n_estimators=cfg.if_trees, max_samples=min(cfg.if_max_samples, len(w_tr)),
                          random_state=seed).fit(w_tr)
    out["iforest"] = -iso.score_samples(windows(xbar, times, T).reshape(len(times), -1))
    return out, {"epoch": ti["best_epoch"], "val": ti["best_val"]}


def fast_scores(cfg, data, xbar, adj, device, seed, times, log):
    """deep / lof / iforest of the fast path. A legacy v2 cache (`mdrad_v2_split*.npz`, its `full_*`
    arrays) holds exactly these and is reused when present; otherwise the fast path is trained here."""
    tag = "-".join(f"{round(r * 100)}" for r in cfg.split)
    v2 = os.path.join(cfg.ckpt_dir, f"mdrad_v2_split{tag}_seed{seed}.npz")
    if os.path.exists(v2):
        z = np.load(v2, allow_pickle=True)
        log(f"  [fast] legacy v2 full-model scores from {v2}")
        return {k: z["full_" + k] for k in ("deep", "lof", "iforest")}, z["info"].item()["full"]["fast"]
    return train_fast(cfg, data, xbar, adj, device, seed, times, log)


# ---------------------------------------------------------------- ranks, fusion, HI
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


def robust_standardise(score, times, data, ref):
    """(score - median) / IQR of the reference minutes of the same group; per column for 2-D scores."""
    out = np.full(score.shape, np.nan)
    grp = data.group[times]
    for g in np.unique(grp):
        r = score[ref & (grp == g)]
        q25, q50, q75 = np.nanpercentile(r, [25, 50, 75], axis=0)
        out[grp == g] = (score[grp == g] - q50) / np.maximum(q75 - q25, 1e-12)
    return out


def fuse(slow_raw, fast_parts, times, data, ref, alpha, by_group=True, join="mean"):
    R = lambda s: ref_rank(s, times, data, ref, by_group)
    slow = R(slow_raw)
    fast = R(np.mean([R(p) for p in fast_parts], axis=0))
    if join == "min":
        return np.minimum(slow, fast), slow, fast
    return alpha * slow + (1 - alpha) * fast, slow, fast


def mdrad_v3_scores(seed, cfg, data, xbar, adj, device, out_dir, log=print):
    """Returns (times, candidates, aux arrays, train info)."""
    times, _ = scoring_times(data, cfg.window)
    tag = "-".join(f"{round(r * 100)}" for r in cfg.split)
    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    cache = os.path.join(cfg.ckpt_dir, f"mdrad_v3_split{tag}_seed{seed}.npz")
    # slow path = MemAAE (comparison-model checkpoint), MGADN for the fixed comparison variant
    mem = _deep_model("memaae", cfg, data, xbar, device, seed, log)
    A = {"slow": score_deep_baseline(mem, xbar, data, times, None, device, seed=seed)}
    slow_ch = memaae_channel_errors(mem, xbar, data, times, device)
    mg = _deep_model("mgadn", cfg, data, xbar, device, seed, log)
    A["mgadn"] = score_deep_baseline(mg, xbar, data, times, None, device, seed=seed)
    own_keys = ("own_proto", "own_rec", "own_proto_ch", "own_rec_ch")
    if (cfg.eval_only or cfg.reuse_ckpt) and os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        A.update({k: z[k] for k in ("deep", "lof", "iforest") + own_keys})
        info = z["info"].item()
    else:
        fast, info_fast = fast_scores(cfg, data, xbar, adj, device, seed, times, log)
        own, info_own = train_own_slow(cfg, data, xbar, adj, device, seed, log)
        A.update(fast)
        A.update(own_slow_scores(own, cfg, data, xbar, times, device))
        info = {"fast": info_fast, "own_slow": info_own}
        np.savez(cache, info=np.array(info, dtype=object), **{k: A[k] for k in ("deep", "lof", "iforest") + own_keys})
        torch.save(own.state_dict(), cache.replace(".npz", "_own_slow.pt"))

    ref = normal_val_mask(times, data, cfg.normal_exclude_last, cfg.normal_exclude_first)
    R = lambda s: ref_rank(s, times, data, ref)
    valid = np.isfinite(A["own_rec"])
    own_slow = np.where(valid, 0.5 * (R(A["own_proto"]) + R(A["own_rec"])), np.nan)
    fast_parts = (A["deep"], A["lof"])
    a = cfg.alpha
    C, aux = {}, {}
    for al in cfg.alpha_sweep:
        C[f"mdrad_a{al:g}"], s_slow, s_fast = fuse(A["slow"], fast_parts, times, data, ref, al)
    _, aux["aux_slow_rank"], aux["aux_fast_rank"] = fuse(A["slow"], fast_parts, times, data, ref, a)
    C[f"mdrad_mgadn_a{a:g}"] = fuse(A["slow"], (A["mgadn"],), times, data, ref, a)[0]
    C[f"mdrad_own_a{a:g}"] = fuse(own_slow, fast_parts, times, data, ref, a)[0]
    C["mdrad_own_a1"] = fuse(own_slow, fast_parts, times, data, ref, 1.0)[0]
    C[f"mdrad_joint_a{a:g}"] = fuse(A["slow"], fast_parts, times, data, ref, a, join="min")[0]
    C[f"mdrad_if_a{a:g}"] = fuse(A["slow"], fast_parts + (A["iforest"],), times, data, ref, a)[0]
    C[f"mdrad_rank_global_a{a:g}"] = fuse(A["slow"], fast_parts, times, data, ref, a, by_group=False)[0]
    C["mdrad_hi"] = robust_standardise(A["slow"], times, data, ref)
    aux.update({"aux_slow": A["slow"], "aux_own_slow": own_slow, "aux_deep": A["deep"], "aux_lof": A["lof"],
                "aux_iforest": A["iforest"], "aux_mgadn": A["mgadn"],
                "aux_slow_ch_z": robust_standardise(slow_ch, times, data, ref),
                "aux_own_rec_ch_z": robust_standardise(A["own_rec_ch"], times, data, ref)})
    return times, C, aux, info
