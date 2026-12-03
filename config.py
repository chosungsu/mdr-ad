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

    # ---- 3.2 Data splitting (chronological, inside each run) ----
    # The paper does not give split ratios; train / val / test per run.
    split: list[float] = field(default_factory=lambda: [0.6, 0.2, 0.2])
    label_last: int = 5                 # 3.9: last 5 points of each run are positive

    # ---- 3.3 Preprocessing ----
    window: int = 5                     # T
    # stride is fixed to 1

    # ---- 3.5 Statistical branch ----
    if_trees: int = 100
    if_max_samples: int = 256
    ocsvm_nu: float = 0.05              # gamma = 1 / Var(train windows)

    # ---- 3.6 Deep representation branch ----
    hidden: int = 32                    # d
    attn_heads: int = 2
    corr_threshold: float = 0.3         # tau_r
    mem_slots: int = 16                 # N
    mem_temperature: float = 0.1        # softmax temperature of cosine addressing (not in paper)
    vae_latent: int = 32                # not in paper
    head_hidden: int = 128              # not in paper
    dropout: float = 0.1

    # ---- 3.7 Training objective ----
    beta_kl: float = 0.01
    beta_ent: float = 0.01
    lambda_adv: float = 0.1
    mgda: bool = True                   # False -> lambda fixed to 1
    # gradient normalisation before min-norm: none | l2 | loss. The paper does not say;
    # with "none" lambda collapses onto the distillation task (smallest gradient) and L_rec diverges.
    mgda_norm: str = "l2"

    # ---- 3.8 Scoring ----
    alpha: float = 0.5
    alpha_sweep: list[float] = field(default_factory=lambda: [0.0, 0.25, 0.5, 0.75, 1.0])
    threshold_q: float = 0.99
    smooth: int = 3
    # s_stat is in [0,1] while s_deep is unbounded. "none" = paper as written,
    # "val_minmax" = rescale s_deep with validation min/max before mixing.
    deep_scale: str = "none"

    # ---- 3.9 Evaluation ----
    # an alert is raised when the smoothed score exceeds the threshold for this many
    # consecutive minutes (1 = the paper's "first exceedance")
    alarm_persist: int = 3
    degradation_window: int = 30        # label-0 test points right before the label region, reported separately

    # ---- 3.10 Training procedure ----
    lr_g: float = 1e-3
    lr_d: float = 1e-4
    batch_size: int = 64
    epochs: int = 200
    patience: int = 20
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    device: str = "auto"

    # ---- run mode ----
    eval_only: bool = False             # load checkpoints instead of training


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
    if cfg.mgda_norm not in ("none", "l2", "loss"):
        parser.error("--mgda-norm must be none | l2 | loss")
    if cfg.deep_scale not in ("none", "val_minmax"):
        parser.error("--deep-scale must be none | val_minmax")
    return cfg
