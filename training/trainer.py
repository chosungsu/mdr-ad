"""3.7 alternating training (D once, then G) and 3.10 procedure."""
from __future__ import annotations

import copy

import torch
from torch.utils.data import DataLoader

from training.losses import TASKS, active_tasks, adv_loss, disc_loss, kl_loss, task_losses
from training.mgda import mgda_ub_weights


def _to(batch: dict, device) -> dict:
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def validation_loss(model, loader: DataLoader, device, tasks=TASKS) -> float:
    """Unweighted sum of the task losses on validation normal windows (early-stopping criterion)."""
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        batch = _to(batch, device)
        L = task_losses(model(batch["x"]), batch)
        total += sum(L[k] for k in tasks).item() * len(batch["x"])
        n += len(batch["x"])
    return total / max(n, 1)


def train_mdrad(model, disc, train_loader: DataLoader, val_loader: DataLoader, cfg, device, log=print) -> dict:
    opt_g = torch.optim.Adam(model.parameters(), lr=cfg.lr_g)
    opt_d = torch.optim.Adam(disc.parameters(), lr=cfg.lr_d)
    tasks = active_tasks(cfg)
    lam = torch.ones(len(tasks), device=device)

    best = {"val": float("inf"), "epoch": 0, "model": None, "disc": None}
    history = []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        disc.train()
        sums = {k: 0.0 for k in (*TASKS, "kl", "ent", "adv", "dis", "sparse")}
        n_batches = 0
        for bi, batch in enumerate(train_loader):
            batch = _to(batch, device)

            # MGDA-UB: recompute lambda once per epoch on the first batch
            if cfg.mgda and bi == 0:
                out = model(batch["x"])
                L = task_losses(out, batch)
                lam = mgda_ub_weights([L[k] for k in tasks], out["z"], cfg.mgda_norm)

            out = model(batch["x"])

            # (1) discriminator step
            loss_d = disc_loss(disc(batch["x"]), disc(out["x_hat"].detach()))
            opt_d.zero_grad()
            loss_d.backward()
            opt_d.step()

            # (2) generator step, Eq. (17)
            L = task_losses(out, batch)
            kl = kl_loss(out["mu"], out["logvar"])
            adv = adv_loss(disc(out["x_hat"]))
            sparse = out["z"].abs().mean()                     # L1 sparsity on Z (after FuSAGNet)
            loss_g = (sum(lam[i] * L[k] for i, k in enumerate(tasks))
                      + cfg.beta_kl * kl + cfg.beta_ent * out["ent"] + cfg.lambda_adv * adv
                      + cfg.beta_sparse * sparse)
            opt_g.zero_grad()
            loss_g.backward()
            opt_g.step()

            for k in TASKS:
                sums[k] += L[k].item()
            sums["kl"] += kl.item()
            sums["ent"] += out["ent"].item()
            sums["adv"] += adv.item()
            sums["dis"] += loss_d.item()
            sums["sparse"] += sparse.item()
            n_batches += 1

        val = validation_loss(model, val_loader, device, tasks)
        row = {k: v / max(n_batches, 1) for k, v in sums.items()}
        row.update({"epoch": epoch, "val": val, "lambda": [round(float(x), 4) for x in lam]})
        history.append(row)
        if epoch == 1 or epoch % 10 == 0:
            log(f"  [ep {epoch:3d}] rec={row['rec']:.3f} fwd={row['fwd']:.3f} bwd={row['bwd']:.3f} "
                f"dist={row['dist']:.3f} kl={row['kl']:.3f} adv={row['adv']:.3f} dis={row['dis']:.3f} "
                f"val={val:.3f} lambda={row['lambda']}")

        if val < best["val"]:
            best.update(val=val, epoch=epoch, model=copy.deepcopy(model.state_dict()),
                        disc=copy.deepcopy(disc.state_dict()))
        elif epoch - best["epoch"] >= cfg.patience:
            log(f"  early stop at epoch {epoch} (best epoch {best['epoch']}, val={best['val']:.4f})")
            break

    model.load_state_dict(best["model"])
    disc.load_state_dict(best["disc"])
    return {"best_epoch": best["epoch"], "best_val": best["val"], "history": history}
