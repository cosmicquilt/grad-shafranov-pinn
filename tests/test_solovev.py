"""the analytic reference has to be right before the pinn is scored against it."""
import numpy as np
import pytest
import torch

from gs_pinn import solovev as sv


@pytest.mark.parametrize("j", range(7))
def test_homogeneous_solutions_are_annihilated(j):
    rng = np.random.default_rng(j)
    x = torch.tensor(rng.uniform(0.3, 1.8, 200), dtype=torch.float64, requires_grad=True)
    y = torch.tensor(rng.uniform(-1.5, 1.5, 200), dtype=torch.float64, requires_grad=True)
    h = sv.homogeneous(x, y)[j]
    res = sv.delta_star(h, x, y)
    assert res.abs().max().item() < 1e-8 * max(1.0, h.abs().max().item())


@pytest.mark.parametrize("name", list(sv.CASES))
def test_solution_satisfies_grad_shafranov(name):
    s = sv.CASES[name]
    pts = sv.sample_interior(s, 500, np.random.default_rng(0))
    x = torch.tensor(pts[:, 0], requires_grad=True)
    y = torch.tensor(pts[:, 1], requires_grad=True)
    p = sv.psi(x, y, s)
    res = sv.delta_star(p, x, y) - sv.source(x, s.A)
    assert res.abs().max().item() < 1e-9


@pytest.mark.parametrize("name", list(sv.CASES))
def test_shape_conditions_hold(name):
    s = sv.CASES[name]
    e, k, d = s.eps, s.kappa, s.delta
    for x0, y0 in [(1 + e, 0.0), (1 - e, 0.0), (1 - d * e, k * e)]:
        assert abs(sv.psi(x0, y0, s)) < 1e-12
    # the flux is small on the whole fitted boundary relative to the axis value
    bx, by = sv.boundary(s, 400)
    pts = sv.sample_interior(s, 4000, np.random.default_rng(1))
    scale = np.abs(sv.psi(pts[:, 0], pts[:, 1], s)).max()
    assert np.abs(sv.psi(bx, by, s)).max() < 0.05 * scale


def test_sampler_stays_inside():
    s = sv.CASES["iter"]
    pts = sv.sample_interior(s, 2000, np.random.default_rng(2))
    bx, by = sv.boundary(s, 400)
    assert sv.inside(pts[:, 0], pts[:, 1], bx, by).all()
    assert pts[:, 0].min() >= 1 - s.eps - 1e-12 and pts[:, 0].max() <= 1 + s.eps + 1e-12
