"""hyperparameter sweep: width x depth x boundary weight, per case, then the best
configuration retrained over several seeds so the headline number has a spread.

    python scripts/sweep.py            # both cases, 4 worker processes
"""
import argparse
import csv
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

GRID = {"width": [16, 32, 64], "depth": [2, 3, 4], "w_bc": [1.0, 10.0, 100.0]}
SWEEP_BUDGET = {"adam_steps": 2000, "lbfgs_steps": 300}
FINAL_BUDGET = {"adam_steps": 4000, "lbfgs_steps": 1000}


def run(kw):
    import torch
    torch.set_num_threads(2)
    from gs_pinn.pinn import Config, train
    _, _, metrics, cfg = train(Config(**kw), verbose=False)
    return {**cfg, **metrics}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cases", nargs="+", default=["iter", "nstx"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--out", default="results")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}

    with ProcessPoolExecutor(args.workers) as pool:
        for case in args.cases:
            jobs = [dict(case=case, width=w, depth=d, w_bc=b, seed=0, **SWEEP_BUDGET)
                    for w, d, b in itertools.product(*GRID.values())]
            rows = list(pool.map(run, jobs))
            rows.sort(key=lambda r: r["rel_l2"])
            with open(out / f"sweep_{case}.csv", "w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(rows[0]))
                wr.writeheader()
                wr.writerows(rows)
            best = {k: rows[0][k] for k in GRID}
            print(f"{case}: best {best} rel_l2 {rows[0]['rel_l2']:.2e} "
                  f"(worst {rows[-1]['rel_l2']:.2e})", flush=True)

            finals = list(pool.map(run, [dict(case=case, seed=s, **best, **FINAL_BUDGET)
                                         for s in range(args.seeds)]))
            errs = np.array([r["rel_l2"] for r in finals])
            mx = np.array([r["rel_max"] for r in finals])
            summary[case] = {
                "best_config": best, "sweep_runs": len(rows),
                "sweep_best_rel_l2": rows[0]["rel_l2"], "sweep_worst_rel_l2": rows[-1]["rel_l2"],
                "seeds": args.seeds,
                "rel_l2_mean": float(errs.mean()), "rel_l2_std": float(errs.std(ddof=1)),
                "rel_l2_worst_seed": float(errs.max()),
                "rel_max_mean": float(mx.mean()),
                "params": finals[0]["params"],
                "seconds_mean": float(np.mean([r["seconds"] for r in finals])),
            }
            print(f"{case}: {args.seeds} seeds rel_l2 {errs.mean():.2e} +/- {errs.std(ddof=1):.1e}",
                  flush=True)

    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
