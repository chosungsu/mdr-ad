"""Hyperparameters of MDRAD, following Section 3 of the paper.

Every field becomes a CLI flag in main.py (`snake_case` -> `--kebab-case`).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field, fields


@dataclass
class Config:
    # ---- I/O ----
    data_path: str = "data/sensor_data_rms2_fixed.csv"
    out_dir: str = "results"
    ckpt_dir: str = "checkpoints"
    fig_dir: str = "paper/figs"         # whole-timeline figures of the first seed ("" = skip)

    # ---- 3.2 Data splitting (chronological, inside each run) ----
    # per key, in time order: the first 70 % is the training span and the last 30 % is the evaluation
    # (test) segment. The last fifth of the training span (56-70 %) is held out of model fitting and is
    # the validation segment: thresholds / FAR calibration, early stopping, rank reference distribution.
    split: list[float] = field(default_factory=lambda: [0.56, 0.14, 0.3])
    label_last: int = 5                 # 3.9: last 5 points of each run are positive

    # ---- 3.3 Preprocessing ----
    window: int = 5                     # T
    # stride is fixed to 1

    # ---- 3.5 Statistical branch ----
    if_trees: int = 100
    if_max_samples: int = 256
    ocsvm_nu: float = 0.05              # gamma = 1 / Var(train windows)
    # detectors averaged into s_stat (any of iforest, ocsvm, lof; on flattened windows).
    # Paper: iforest ocsvm. Current setting: iforest lof (OC-SVM is left to the ablations).
    stat_models: list[str] = field(default_factory=lambda: ["iforest", "lof"])

    # ---- LOF baseline (per time step, per group) ----
    lof_neighbors: int = 20

    # ---- 3.6 Deep representation branch ----
    hidden: int = 32                    # d
    attn_heads: int = 2
    corr_threshold: float = 0.3         # tau_r
    mem_slots: int = 16                 # N
    mem_temperature: float = 0.1        # softmax temperature of cosine addressing (not in paper)
    vae_latent: int = 32                # not in paper
    head_hidden: int = 128              # not in paper
    dropout: float = 0.1
    # time-oriented GAT over the T steps of each sensor (after MTAD-GAT), concatenated with the
    # sensor GAT output before the memory. False = original single (spatial) GAT.
    temporal_gat: bool = True
    temporal_gat_width: int = 1         # step i linked to steps within this distance
    # ablation switches (research plan A3-A7); all True = full MDRAD. A5 = --temporal-gat false
    use_memory: bool = True             # A3 False: Z = GAT output only, no memory read-out, no L_ent
    use_spatial_gat: bool = True        # A4 False: no sensor (spatial) GAT; the temporal GAT stays
    use_gat: bool = True                # False: no sensor and no time GAT (both), kept for older runs
    use_fb_heads: bool = True           # A6 (with use_distill False): no forward / backward heads
    use_distill: bool = True            # A7 False: no distillation head (loss)
    use_bwd: bool = True                # False: no backward head (the v2 fast path sets this itself)

    # ---- MDRAD v3 (scoring/mdrad.py, revised v2): MemAAE slow path + v2 fast path, validation ranks
    # ---- MDRAD v2 (scoring/mdrad_v2.py): slow path (M1) + fast path (M2) + cross-fitted ranks (M3)
    mdrad_version: str = "v3"           # v3 | v2 | v1 (the Section 3 model: deep branch + IF/LOF branch)
    own_slow_mem_slots: int = 32        # v3 variant: own patch-wise slow path, memory-only decoder (chosen here)
    own_slow_epochs: int = 3000         # v3 variant: epoch cap of the own slow path (early stopping on val rec stops it first)
    slow_window: int = 60               # M1 window (minutes); V8: 30 / 100
    slow_patch: int = 10                # M1 patch = one ~10-min process cycle; V8: 5
    slow_mem_slots: int = 10            # M1 normal prototypes (K-means initialised)
    slow_use_memory: bool = True        # V7 False: no prototypes, slow score = window reconstruction error
    crossfit_blocks: int = 4            # M3 time blocks of the training span left out in turn

    # ---- 3.7 Training objective ----
    beta_kl: float = 0.01
    beta_ent: float = 0.01
    lambda_adv: float = 0.1
    beta_sparse: float = 0.01           # L1 sparsity on Z, mean |z| (after FuSAGNet); 0 = off
    mgda: bool = True                   # False -> lambda fixed to 1
    # gradient normalisation before min-norm: none | l2 | loss. The paper does not say;
    # with "none" lambda collapses onto the distillation task (smallest gradient) and L_rec diverges.
    mgda_norm: str = "l2"

    # ---- 3.8 Scoring ----
    alpha: float = 0.5
    alpha_sweep: list[float] = field(default_factory=lambda: [0.0, 0.25, 0.5, 0.75, 1.0])
    threshold_q: float = 0.99           # alert threshold
    warn_q: float = 0.95                # warning line in the figures only (not used for metrics)
    smooth: int = 3
    # s_stat is in [0,1] while s_deep is unbounded. "none" = paper as written,
    # "val_minmax" = rescale s_deep with validation min/max before mixing.
    deep_scale: str = "none"
    # how s_stat and s_deep are mixed: "rank" = alpha-mix of group-wise validation percentile
    # ranks (scale-free), "linear" = alpha-mix of the raw scores (original Eq. 20)
    fusion: str = "rank"
    # extra fusions scored at alpha (from the same run): "zscore" = alpha-mix of group-wise validation
    # z-scores (A3), "rank_global" = percentile ranks among all validation times, no groups (A4)
    fusion_ablations: list[str] = field(default_factory=lambda: ["zscore", "rank_global"])
    # clip IF / OC-SVM scores to [0,1] when scoring (the distillation target is always clipped).
    # True saturates the validation threshold at 1.0.
    stat_clip: bool = False

    # ---- 3.9 Evaluation ----
    # an alert is raised when the smoothed score exceeds the threshold for this many
    # consecutive minutes (1 = the paper's "first exceedance"); 10 for every method
    alarm_persist: int = 10
    # methods whose alert needs a longer run of exceedances (minutes); the others use alarm_persist
    long_persist: int = 10
    long_persist_methods: list[str] = field(default_factory=lambda: ["none"])
    # lead time is also reported at these validation quantiles (= fixed false-alarm budgets on
    # normal validation data: 5 %, 1 %, 0 % of validation minutes above the threshold)
    lead_qs: list[float] = field(default_factory=lambda: [0.95, 0.99, 1.0])
    degradation_window: int = 30        # label-0 test points right before the label region, reported separately
    # last minutes of each run treated as possibly degraded: never used as normal data (train /
    # validation statistics). With split 50/20/30 the test segment (>= 75 min) always covers them.
    normal_exclude_last: int = 10
    # first minutes after each (re)start: restart transient. Kept for training, left out of the
    # calibration statistics (validation-normal data). With split 56/14/30 validation starts at
    # >= 140 min, so nothing is removed unless the split changes.
    normal_exclude_first: int = 30

    # ---- deep comparison models (baselines/deep_models.py) ----
    deep_baselines: list[str] = field(default_factory=lambda: [
        "mad_gan", "tadgan", "mtad_gat", "mgadn", "memaae", "lstm_ed"])
    dl_window: int = 20                 # unused: each deep model uses its repository / paper window
    dl_ckpt_dir: str = "checkpoints_dl" # checkpoints of the deep comparison models
    dl_epochs: int = 100
    dl_patience: int = 10

    # ---- 3.10 Training procedure ----
    lr_g: float = 1e-3
    lr_d: float = 1e-4
    batch_size: int = 64
    epochs: int = 200
    patience: int = 20
    seeds: list[int] = field(default_factory=lambda: list(range(10)))
    device: str = "auto"

    # ---- run mode ----
    eval_only: bool = False             # load checkpoints instead of training
    reuse_ckpt: bool = False            # load a seed's MDRAD checkpoint if it exists, else train it
    run_mdrad: bool = True              # False = comparison models only (no MDRAD training / scores)


def _str2bool(v: str) -> bool:
    if v.lower() in ("1", "true", "yes", "y"):
        return True
    if v.lower() in ("0", "false", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"boolean expected, got {v!r}")


def parse_config(argv=None) -> Config:
    parser = argparse.ArgumentParser(description="MDRAD (paper Section 3) — train / evaluate")
    defaults = Config()
    for f in fields(Config):
        flag = "--" + f.name.replace("_", "-")
        default = getattr(defaults, f.name)
        if isinstance(default, bool):
            parser.add_argument(flag, type=_str2bool, default=default, metavar="BOOL")
        elif isinstance(default, list):
            elem = type(default[0]) if default else float
            parser.add_argument(flag, type=elem, nargs="+", default=default)
        else:
            parser.add_argument(flag, type=type(default), default=default)
    ns = parser.parse_args(argv)
    cfg = Config(**vars(ns))
    if abs(sum(cfg.split) - 1.0) > 1e-6 or len(cfg.split) != 3:
        parser.error("--split needs three ratios summing to 1")
    if any(f not in ("zscore", "rank_global", "none") for f in cfg.fusion_ablations):
        parser.error("--fusion-ablations takes zscore rank_global (or none)")
    if cfg.mgda_norm not in ("none", "l2", "loss"):
        parser.error("--mgda-norm must be none | l2 | loss")
    if not cfg.stat_models or any(m not in ("iforest", "ocsvm", "lof") for m in cfg.stat_models):
        parser.error("--stat-models takes one or more of iforest ocsvm lof")
    if any(m not in ("mad_gan", "tadgan", "mtad_gat", "mgadn", "memaae", "lstm_ed", "none") for m in cfg.deep_baselines):
        parser.error("--deep-baselines takes mad_gan tadgan mtad_gat mgadn memaae lstm_ed (or none)")
    if cfg.fusion not in ("rank", "linear"):
        parser.error("--fusion must be rank | linear")
    if cfg.mdrad_version not in ("v1", "v2", "v3"):
        parser.error("--mdrad-version must be v1 | v2 | v3")
    if cfg.deep_scale not in ("none", "val_minmax"):
        parser.error("--deep-scale must be none | val_minmax")
    return cfg
