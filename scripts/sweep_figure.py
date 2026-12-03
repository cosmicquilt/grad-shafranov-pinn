"""plot the sweep: relative l2 error against boundary weight, per width and depth."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path("results")
cases = ["iter", "nstx"]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, constrained_layout=True)
for ax, case in zip(axes, cases):
    rows = list(csv.DictReader(open(out / f"sweep_{case}.csv")))
    for depth, marker in [("2", "o"), ("3", "s"), ("4", "^")]:
        for width, color in [("16", "tab:blue"), ("32", "tab:orange"), ("64", "tab:green")]:
            pts = sorted((float(r["w_bc"]), float(r["rel_l2"])) for r in rows
                         if r["depth"] == depth and r["width"] == width)
            ax.plot(*zip(*pts), marker=marker, color=color, lw=0.8, alpha=0.8,
                    label=f"{width} wide, {depth} deep")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("boundary loss weight")
    ax.set_title(case)
    ax.grid(alpha=0.3, which="both")
axes[0].set_ylabel("relative l2 error vs analytic")
axes[1].legend(fontsize=7, ncol=3, loc="upper center")
fig.savefig(out / "sweep.png", dpi=130)
