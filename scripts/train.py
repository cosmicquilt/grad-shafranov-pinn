"""train one pinn and save its metrics, loss history and a comparison figure.

    python scripts/train.py --case iter
    python scripts/train.py --case nstx --width 48 --depth 4
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gs_pinn import solovev as sv
from gs_pinn.pinn import Config, train


def figure(model, s, name, path, metrics):
    bx, by = sv.boundary(s, 400)
    gx, gy = np.meshgrid(np.linspace(bx.min(), bx.max(), 220),
                         np.linspace(by.min(), by.max(), 300))
    mask = sv.inside(gx.ravel(), gy.ravel(), bx, by).reshape(gx.shape)
    true = np.where(mask, sv.psi(gx, gy, s), np.nan)
    with torch.no_grad():
        pred = model(torch.tensor(gx.ravel()), torch.tensor(gy.ravel())).numpy().reshape(gx.shape)
    pred = np.where(mask, pred, np.nan)
    err = np.abs(pred - true) / np.nanmax(np.abs(true))

    fig, ax = plt.subplots(1, 3, figsize=(11, 5.2), constrained_layout=True)
    levels = np.linspace(np.nanmin(true), np.nanmax(true), 16)
    for a, f, t in [(ax[0], true, "analytic solov'ev"), (ax[1], pred, "pinn")]:
        c = a.contourf(gx, gy, f, levels=levels, cmap="viridis")
        a.contour(gx, gy, f, levels=levels, colors="k", linewidths=0.4)
        a.set_title(t)
        fig.colorbar(c, ax=a, shrink=0.8, label="normalized flux psi")
    c = ax[2].contourf(gx, gy, err, 20, cmap="magma")
    ax[2].set_title(f"|error| / max|psi|\nrelative l2 = {metrics['rel_l2']:.1e}")
    fig.colorbar(c, ax=ax[2], shrink=0.8)
    for a in ax:
        a.plot(np.r_[bx, bx[0]], np.r_[by, by[0]], "w-", lw=1)
        a.set_aspect("equal")
        a.set_xlabel("x = R / R0")
    ax[0].set_ylabel("y = Z / R0")
    fig.suptitle(f"{name}: eps={s.eps}, kappa={s.kappa}, delta={s.delta}, A={s.A}")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def loss_plot(history, path):
    steps = [h["step"] for h in history]
    fig, ax = plt.subplots(figsize=(6, 3.6), constrained_layout=True)
    ax.semilogy(steps, [h["loss_pde"] for h in history], label="pde residual")
    ax.semilogy(steps, [h["loss_bc"] for h in history], label="boundary")
    ax.semilogy(steps, [h["rel_l2"] for h in history], "k--", label="relative l2 error")
    ax.axvline(history[-2]["step"] if len(history) > 1 else 0, color="gray", lw=0.6)
    ax.set_xlabel("step (adam, then l-bfgs)")
    ax.legend()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    for k, v in vars(Config()).items():
        p.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    p.add_argument("--out", default="results")
    args = p.parse_args()
    cfg = Config(**{k: getattr(args, k) for k in vars(Config())})

    model, history, metrics, cfg_d = train(cfg)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    s = sv.CASES[cfg.case]
    figure(model, s, cfg.case, out / f"{cfg.case}_solution.png", metrics)
    loss_plot(history, out / f"{cfg.case}_training.png")
    (out / f"{cfg.case}.json").write_text(json.dumps(
        {"config": cfg_d, "metrics": metrics, "history": history}, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
