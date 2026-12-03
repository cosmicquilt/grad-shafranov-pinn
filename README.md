# grad-shafranov pinn: tokamak equilibria from physics alone

a physics-informed neural network (pytorch) that solves the grad-shafranov equation
for an axisymmetric tokamak plasma, scored against the exact analytic solov'ev
solution for two very different shapes: a conventional iter-like tokamak and a
tight-aspect-ratio spherical tokamak (nstx-like).

**headline.** over 5 training seeds each, the pinn reaches a relative l2 error of
**0.024% ± 0.007%** (iter-like) and **0.026% ± 0.013%** (spherical tokamak) against
the analytic flux. the worst seed is 0.031% and 0.046%. the network never sees the
solution inside the plasma: it learns only from the pde residual at interior points
and the flux on the boundary.

![iter-like case: analytic solov'ev flux, the pinn's flux, and the pointwise error, which stays below 0.07% of the peak flux and sits mostly along the boundary](results/iter_solution.png)

![spherical-tokamak case (eps = 0.78, kappa = 2): same comparison, error below 0.09% of the peak flux](results/nstx_solution.png)

## the problem

in normalized coordinates x = R/R0, y = Z/R0, with the flux psi scaled by psi0, the
grad-shafranov equation with solov'ev profiles (p' and FF' constant) is

```
delta* psi  =  x d/dx( (1/x) dpsi/dx ) + d2psi/dy2  =  (1 - A) x^2 + A
```

on a d-shaped cross-section `x = 1 + eps cos(t + arcsin(delta) sin t)`,
`y = eps kappa sin t`. cerfon and freidberg (2010) give an exact solution: a particular
part plus seven up-down symmetric homogeneous polynomials whose coefficients are fixed
by the shape. `gs_pinn/solovev.py` builds that 7x7 system and solves it.

| case | eps | kappa | delta | A |
|---|---|---|---|---|
| iter-like | 0.32 | 1.7 | 0.33 | -0.155 |
| spherical tokamak (nstx-like) | 0.78 | 2.0 | 0.35 | -0.05 |

**the reference is tested before anything is scored against it.**
`tests/test_solovev.py` checks with autograd that all seven homogeneous solutions are
annihilated by delta*, that the full solution satisfies the pde to 1e-9 at 500 random
interior points, that the three shape points sit exactly on psi = 0, and that the
interior sampler never leaves the boundary.

## the network

- a tanh mlp from (x, y) to psi. inputs are mapped to roughly [-1, 1]^2 using eps and
  kappa, and the output is scaled by eps^2, the natural size of psi when delta* psi ~ 1
  over a length eps. both cases then train in o(1) units with no per-case tuning.
- loss = mean squared pde residual at 2,000 interior collocation points (delta* via
  autograd) + w_bc x mean squared boundary error at 400 boundary points, where the
  boundary target is the analytic flux there (dirichlet data only).
- adam (cosine-decayed learning rate) for 4,000 steps, then l-bfgs with a strong-wolfe
  line search for up to 1,000 iterations, all in float64. adam gets to about 0.2% error.
  l-bfgs takes it the last order of magnitude.
- the error is scored on 20,000 fresh interior points that were not used for training.

## hyperparameter sweep

27 configurations per case (width 16/32/64 x depth 2/3/4 x boundary weight 1/10/100),
then the best configuration retrained over 5 seeds.

![relative error against boundary weight for every width and depth: a weight of 10 is best for most architectures in both cases](results/sweep.png)

| case | best config | params | sweep best / worst | 5 seeds, mean ± sd |
|---|---|---|---|---|
| iter-like | 32 wide, 2 deep, w_bc = 10 | 1,185 | 0.022% / 0.61% | 0.024% ± 0.007% |
| spherical tokamak | 64 wide, 3 deep, w_bc = 10 | 8,577 | 0.039% / 0.23% | 0.026% ± 0.013% |

what the sweep shows:
- **the boundary weight matters as much as the size of the network.** w_bc = 10 is best
  for most architectures in both cases, and both overall winners use it. too low and the
  boundary drifts. too high and the optimizer neglects the interior residual (the
  16-wide, 2-deep iter net is 6x worse at 100 than at 10). across all 27 runs, the
  worst configuration is 28x worse than the best.
- **the spherical tokamak needs a bigger network.** with eps = 0.78 the plasma
  reaches x ≈ 0.22, where the 1/x term in delta* is large, and the flux surfaces crowd
  against the outboard edge.
- **the error lives at the boundary.** the boundary condition is enforced softly, through
  the loss, so the largest errors sit along the edge, several times larger than in the
  interior. a hard constraint (multiplying the network by a function that vanishes on
  the boundary) is the obvious next step.

full per-run numbers are in `results/sweep_*.csv` and `results/summary.json`.

## limits

- **solov'ev is the simplest equilibrium.** the right-hand side is a fixed function of x.
  real equilibria have nonlinear p'(psi) and FF'(psi), so the pde becomes nonlinear
  in psi. solov'ev is used here because it has an exact answer to score against.
- **fixed boundary.** the plasma edge is prescribed. free-boundary equilibria, where the
  edge comes from coil currents, are a harder problem.
- **dirichlet data comes from the analytic solution.** this keeps the comparison exact.
  a real solver would take the boundary from measurements or a coil model.
- **axisymmetric only.** grad-shafranov assumes toroidal symmetry. stellarators do not
  have it and need full 3d equilibrium codes.

## run it

```bash
pip install -r requirements.txt        # cpu is plenty
pytest -q                              # analytic reference checks
python scripts/train.py --case iter --width 32 --depth 2 --w-bc 10 --adam-steps 4000 --lbfgs-steps 1000
python scripts/train.py --case nstx --width 64 --depth 3 --w-bc 10 --adam-steps 4000 --lbfgs-steps 1000
python scripts/sweep.py                # 54 sweep runs + 10 seed runs, ~15 min on 8 cores
python scripts/sweep_figure.py
```

each final run takes 1.5–3 minutes on a laptop cpu.

## layout

```
gs_pinn/solovev.py     analytic solution, delta* operator, boundary, sampler
gs_pinn/pinn.py        network, losses, adam + l-bfgs training, evaluation
scripts/train.py       one run -> metrics json, solution and training figures
scripts/sweep.py       grid sweep + multi-seed retrain of the best config
tests/                 checks on the analytic reference
results/               committed outputs behind every number above
```

## reference

a. j. cerfon and j. p. freidberg, "'one size fits all' analytic solutions to the
grad-shafranov equation," *physics of plasmas* 17, 032502 (2010).
