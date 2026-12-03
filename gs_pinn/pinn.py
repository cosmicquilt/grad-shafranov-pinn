"""a physics-informed network for the solov'ev grad-shafranov problem.

the network never sees interior values of the analytic solution. it is trained
only on the pde residual at interior collocation points and on dirichlet data
(the analytic flux) at the boundary. the analytic solution is then used to score it.
"""
import time
from dataclasses import dataclass, asdict

import numpy as np
import torch
from torch import nn

from . import solovev as sv

torch.set_default_dtype(torch.float64)


class PINN(nn.Module):
    def __init__(self, s: sv.Shape, width=32, depth=3):
        super().__init__()
        layers, d_in = [], 2
        for _ in range(depth):
            layers += [nn.Linear(d_in, width), nn.Tanh()]
            d_in = width
        layers.append(nn.Linear(d_in, 1))
        self.net = nn.Sequential(*layers)
        # map the plasma cross-section onto roughly [-1, 1]^2, and scale the
        # output by eps^2, the natural size of psi when delta* psi ~ 1 over a length eps
        self.s = s
        self.out_scale = s.eps**2

    def forward(self, x, y):
        u = (x - 1) / self.s.eps
        v = y / (self.s.eps * self.s.kappa)
        return self.out_scale * self.net(torch.stack([u, v], -1)).squeeze(-1)


@dataclass
class Config:
    case: str = "iter"
    width: int = 32
    depth: int = 3
    w_bc: float = 10.0
    n_interior: int = 2000
    n_boundary: int = 400
    adam_steps: int = 3000
    adam_lr: float = 1e-3
    lbfgs_steps: int = 500
    seed: int = 0


def _tensors(a):
    return torch.tensor(a, requires_grad=True)


def losses(model, xi, yi, xb, yb, gb):
    s = model.s
    res = sv.delta_star(model(xi, yi), xi, yi) - sv.source(xi, s.A)
    bc = (model(xb, yb) - gb) / s.eps**2
    return (res**2).mean(), (bc**2).mean()


def evaluate(model, s: sv.Shape, n=20000, seed=123):
    pts = sv.sample_interior(s, n, np.random.default_rng(seed))
    x, y = torch.tensor(pts[:, 0]), torch.tensor(pts[:, 1])
    with torch.no_grad():
        pred = model(x, y).numpy()
    true = sv.psi(pts[:, 0], pts[:, 1], s)
    err = pred - true
    return {
        "rel_l2": float(np.linalg.norm(err) / np.linalg.norm(true)),
        "rel_max": float(np.abs(err).max() / np.abs(true).max()),
    }


def train(cfg: Config, log_every=500, verbose=True):
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    s = sv.CASES[cfg.case]

    pts = sv.sample_interior(s, cfg.n_interior, rng)
    xi, yi = _tensors(pts[:, 0]), _tensors(pts[:, 1])
    bx, by = sv.boundary(s, cfg.n_boundary)
    xb, yb = torch.tensor(bx), torch.tensor(by)
    gb = torch.tensor(sv.psi(bx, by, s))  # dirichlet data only, never interior values

    model = PINN(s, cfg.width, cfg.depth)
    history, t0 = [], time.time()

    def record(step, phase):
        lp, lb = losses(model, xi, yi, xb, yb, gb)
        m = evaluate(model, s, n=4000)
        history.append({"step": step, "phase": phase, "loss_pde": lp.item(),
                        "loss_bc": lb.item(), **m})
        if verbose:
            print(f"{phase:5s} {step:5d}  pde {lp.item():.2e}  bc {lb.item():.2e}  "
                  f"rel_l2 {m['rel_l2']:.2e}  ({time.time() - t0:.0f}s)", flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=cfg.adam_lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.adam_steps)
    for step in range(cfg.adam_steps):
        opt.zero_grad()
        lp, lb = losses(model, xi, yi, xb, yb, gb)
        (lp + cfg.w_bc * lb).backward()
        opt.step()
        sched.step()
        if step % log_every == 0:
            record(step, "adam")

    lbfgs = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=cfg.lbfgs_steps,
                              history_size=50, line_search_fn="strong_wolfe",
                              tolerance_grad=1e-12, tolerance_change=1e-15)

    def closure():
        lbfgs.zero_grad()
        lp, lb = losses(model, xi, yi, xb, yb, gb)
        loss = lp + cfg.w_bc * lb
        loss.backward()
        return loss

    if cfg.lbfgs_steps:
        lbfgs.step(closure)
    record(cfg.adam_steps + cfg.lbfgs_steps, "final")

    metrics = {**evaluate(model, s), "seconds": time.time() - t0,
               "params": sum(p.numel() for p in model.parameters())}
    return model, history, metrics, asdict(cfg)
