"""
Example 5.3: hydrogen-type oscillation without Lagrange multipliers.

The run without multipliers uses the same output schedule as the constrained run:
- real and imaginary wave-function slices on z=0,
- mass and energy histories,
- zero multiplier columns for compatibility (multipliers are disabled).

Outputs are written to:
    example53_corrected_k1_unconstrained_outputs/ (never overwrites an existing run)
"""

import csv
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.append(ROOT)
PACKAGES = os.path.join(os.path.dirname(ROOT), "Packages")
if PACKAGES not in sys.path:
    sys.path.append(PACKAGES)

from ngsolve37_compat import bootstrap_ngsolve37

bootstrap_ngsolve37()

from ngsolve import CF, InnerProduct, Integrate, curl, exp, grad, sqrt, x, y, z

from ms_solver_conservative_periodic_fixed import (
    MSGaussConservativePeriodic,
)
from periodic_local_refined_mesh_helper import make_periodic_mesh_localref


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

L = 5.0
EPS = 1.0e-1

T = 7.0
DT = 0.2
ORDER = 1
K = 1
GLOBAL_MAXH = 1.2
SLICE_COUNT = 81
Z_SLICE = 0.0

OUTPUT_DIR = os.path.join(ROOT, "example53_corrected_k1_unconstrained_outputs")
SNAPSHOT_STEPS = {
    0: 0.0,
    5: 1.0,
    10: 2.0,
    15: 3.0,
    20: 4.0,
    25: 5.0,
    30: 6.0,
    35: 7.0,
}

LOCAL_LEVELS = [
    (2.00, 0.45, 0.16),
    (1.30, 0.28, 0.10),
    (0.80, 0.18, 0.06),
    (0.45, 0.12, 0.035),
    (0.25, 0.08, 0.020),
]


def r_eps():
    return sqrt(x * x + y * y + z * z + EPS * EPS)


def psi0_re(t):
    return (3.141592653589793 ** -0.5) * exp(-r_eps())


def psi0_im(t):
    return CF(0)


def V_func(t):
    return -1.0 / r_eps()


def zero_vec(t):
    return CF((0, 0, 0))


def compute_mass(solver):
    return float(
        Integrate(
            solver.ure_n * solver.ure_n + solver.uim_n * solver.uim_n,
            solver.mesh,
            order=2 * solver.order + 4,
        )
    )


def compute_energy(solver, integration_order=None):
    psi_sq = solver.ure_n * solver.ure_n + solver.uim_n * solver.uim_n
    grad_part = InnerProduct(grad(solver.ure_n), grad(solver.ure_n)) + InnerProduct(
        grad(solver.uim_n), grad(solver.uim_n)
    )
    A_sq = InnerProduct(solver.A_n, solver.A_n)
    coupling = 2.0 * InnerProduct(
        solver.A_n,
        solver.ure_n * grad(solver.uim_n) - solver.uim_n * grad(solver.ure_n),
    )
    field_part = InnerProduct(solver.E_n, solver.E_n) + curl(solver.A_n) * curl(solver.A_n)
    potential_part = V_func(0.0) * psi_sq
    total = (
        0.5 * (grad_part + A_sq * psi_sq + coupling)
        + potential_part
        + 0.5 * field_part
    )
    # Match the potential term assembled with dx(bonus_intorder=solver.bio).
    q = 2 * solver.order + solver.bio if integration_order is None else integration_order
    return float(Integrate(total, solver.mesh, order=q))


def sample_slice(mesh, solver, grid_axis, z0):
    nx = len(grid_axis)
    re_vals = [[0.0] * nx for _ in range(nx)]
    im_vals = [[0.0] * nx for _ in range(nx)]
    for i, px in enumerate(grid_axis):
        for j, py in enumerate(grid_axis):
            p = mesh(px, py, z0)
            re_vals[j][i] = float(solver.ure_n(p))
            im_vals[j][i] = float(solver.uim_n(p))
    return re_vals, im_vals


def save_slice_csv(path, grid_axis, z0, re_vals, im_vals):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["x", "y", "z", "psi_re", "psi_im"])
        for j, py in enumerate(grid_axis):
            for i, px in enumerate(grid_axis):
                writer.writerow([px, py, z0, re_vals[j][i], im_vals[j][i]])


def get_lagrange_multipliers(solver):
    if not solver.enforce_invariants:
        return 0.0, 0.0
    comp = solver._get_gfu_components()
    lam1 = float(comp[4 * solver.k].vec.FV().NumPy()[0])
    lam2 = float(comp[4 * solver.k + 1].vec.FV().NumPy()[0])
    return lam1, lam2


def main():
    from example53_runtime import run
    return run(sys.modules[__name__])

if __name__ == "__main__":
    sys.exit(main())
