"""analytic solov'ev equilibria in the cerfon-freidberg normalization.

with x = R/R0, y = Z/R0 and psi normalized by psi0, the grad-shafranov equation
for solov'ev profiles (p' and FF' constant) reduces to

    x d/dx( (1/x) dpsi/dx ) + d2psi/dy2 = (1 - A) x^2 + A

the solution is a particular part plus seven up-down symmetric homogeneous
polynomials whose coefficients are fixed by a shape (inverse aspect ratio eps,
elongation kappa, triangularity delta).

reference: a. j. cerfon and j. p. freidberg, "one size fits all" analytic
solutions to the grad-shafranov equation, phys. plasmas 17, 032502 (2010).
"""
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class Shape:
    eps: float    # inverse aspect ratio a / R0
    kappa: float  # elongation
    delta: float  # triangularity
    A: float      # pressure / toroidal-field profile mix


# two reference shapes: a conventional tokamak and a spherical tokamak
CASES = {
    "iter": Shape(eps=0.32, kappa=1.7, delta=0.33, A=-0.155),
    "nstx": Shape(eps=0.78, kappa=2.0, delta=0.35, A=-0.05),
}


def _log(x):
    return torch.log(x) if isinstance(x, torch.Tensor) else np.log(x)


def particular(x, y, A):
    return x**4 / 8 + A * (0.5 * x**2 * _log(x) - x**4 / 8)


def homogeneous(x, y):
    """the seven up-down symmetric homogeneous solutions (delta* psi_i = 0)."""
    L = _log(x)
    return [
        x**0 + 0 * y,
        x**2 + 0 * y,
        y**2 - x**2 * L,
        x**4 - 4 * x**2 * y**2,
        2 * y**4 - 9 * y**2 * x**2 + 3 * x**4 * L - 12 * x**2 * y**2 * L,
        x**6 - 12 * x**4 * y**2 + 8 * x**2 * y**4,
        8 * y**6 - 140 * y**4 * x**2 + 75 * y**2 * x**4 - 15 * x**6 * L
        + 180 * x**4 * y**2 * L - 120 * x**2 * y**4 * L,
    ]


def _grad(f, wrt):
    """d f / d wrt, returning zeros when f does not depend on wrt."""
    if not f.requires_grad:
        return torch.zeros_like(wrt)
    return torch.autograd.grad(f, wrt, torch.ones_like(f), create_graph=True,
                               allow_unused=True, materialize_grads=True)[0]


def delta_star(psi, x, y):
    """grad-shafranov operator x d/dx((1/x) dpsi/dx) + d2psi/dy2 via autograd."""
    px, py = _grad(psi, x), _grad(psi, y)
    return _grad(px, x) - px / x + _grad(py, y)


def source(x, A):
    return (1 - A) * x**2 + A


def _derivs(f, x0, y0):
    """f, f_x, f_y, f_xx, f_yy of a torch function at one point (float64)."""
    x = torch.tensor(x0, dtype=torch.float64, requires_grad=True)
    y = torch.tensor(y0, dtype=torch.float64, requires_grad=True)
    v = f(x, y)
    fx, fy = _grad(v, x), _grad(v, y)
    return [t.item() for t in (v, fx, fy, _grad(fx, x), _grad(fy, y))]


def coefficients(s: Shape) -> np.ndarray:
    """solve the 7x7 linear system for the homogeneous coefficients c_1..c_7."""
    e, k, d = s.eps, s.kappa, s.delta
    a = np.arcsin(d)
    N1 = -(1 + a) ** 2 / (e * k**2)   # curvature at the outer equatorial point
    N2 = (1 - a) ** 2 / (e * k**2)    # curvature at the inner equatorial point
    N3 = -k / (e * np.cos(a) ** 2)    # curvature at the top point
    outer, inner, top = (1 + e, 0.0), (1 - e, 0.0), (1 - d * e, k * e)

    def rows(f):
        o, i, t = _derivs(f, *outer), _derivs(f, *inner), _derivs(f, *top)
        return [
            o[0],                 # psi(outer) = 0
            i[0],                 # psi(inner) = 0
            t[0],                 # psi(top) = 0
            t[1],                 # psi_x(top) = 0 (top is a maximum in y)
            o[4] + N1 * o[1],     # boundary curvature at outer point
            i[4] + N2 * i[1],     # boundary curvature at inner point
            t[3] + N3 * t[2],     # boundary curvature at top point
        ]

    M = np.array([rows(lambda x, y, j=j: homogeneous(x, y)[j]) for j in range(7)]).T
    b = -np.array(rows(lambda x, y: particular(x, y, s.A)))
    return np.linalg.solve(M, b)


def psi(x, y, s: Shape, c=None):
    """analytic normalized flux; works on numpy arrays or torch tensors."""
    c = coefficients(s) if c is None else c
    out = particular(x, y, s.A)
    for ci, h in zip(c, homogeneous(x, y)):
        out = out + float(ci) * h
    return out


def boundary(s: Shape, n: int):
    """the d-shaped plasma boundary x = 1 + eps cos(t + a sin t), y = eps kappa sin t."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    a = np.arcsin(s.delta)
    return 1 + s.eps * np.cos(t + a * np.sin(t)), s.eps * s.kappa * np.sin(t)


def inside(px, py, bx, by):
    """vectorized even-odd ray casting against the closed polygon (bx, by)."""
    res = np.zeros(px.shape, dtype=bool)
    xj, yj = np.roll(bx, 1), np.roll(by, 1)
    for x1, y1, x2, y2 in zip(bx, by, xj, yj):
        crosses = (y1 > py) != (y2 > py)
        xint = x1 + (py - y1) * (x2 - x1) / (y2 - y1 + 1e-300)
        res ^= crosses & (px < xint)
    return res


def sample_interior(s: Shape, n: int, rng: np.random.Generator, n_poly: int = 400):
    """uniform points inside the boundary by rejection from the bounding box."""
    bx, by = boundary(s, n_poly)
    pts = []
    while sum(len(p) for p in pts) < n:
        x = rng.uniform(bx.min(), bx.max(), 4 * n)
        y = rng.uniform(by.min(), by.max(), 4 * n)
        m = inside(x, y, bx, by)
        pts.append(np.stack([x[m], y[m]], 1))
    return np.concatenate(pts)[:n]
