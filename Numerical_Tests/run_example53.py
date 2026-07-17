"""
Example 5.3: hydrogen-type oscillation on a periodic box.

This script generates the data used by the Example 5.3 figures:
- real and imaginary wave-function slices on z=0,
- mass and energy histories,
- Lagrange multiplier histories.

Outputs are written to:
    example53_outputs/
"""

import csv
import os
import sys
import time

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


sys.stdout.reconfigure(line_buffering=True)

L = 5.0
EPS = 1.0e-1

T = 7.0
DT = 0.2
ORDER = 1
K = 2
GLOBAL_MAXH = 1.2
SLICE_COUNT = 81
Z_SLICE = 0.0

OUTPUT_DIR = os.path.join(ROOT, "example53_outputs")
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


def compute_energy(solver):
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
    return float(Integrate(total, solver.mesh, order=2 * solver.order + 4))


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
    comp = solver._get_gfu_components()
    lam1 = float(comp[4 * solver.k].vec.FV().NumPy()[0])
    lam2 = float(comp[4 * solver.k + 1].vec.FV().NumPy()[0])
    return lam1, lam2


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    n_steps = int(round(T / DT))
    mesh = make_periodic_mesh_localref(
        half_width=L,
        global_maxh=GLOBAL_MAXH,
        local_levels=LOCAL_LEVELS,
    )
    solver = MSGaussConservativePeriodic(
        mesh=mesh,
        order=ORDER,
        k=K,
        dt=DT,
        N_T=n_steps,
        exact_u_re=psi0_re,
        exact_u_im=psi0_im,
        exact_a=zero_vec,
        exact_e=zero_vec,
        V_func=V_func,
        f_re_func=None,
        f_im_func=None,
        g_func=None,
        enforce_invariants=True,
        newton_tol=1.0e-10,
        newton_maxiter=60,
    )

    times = [0.0]
    masses = [compute_mass(solver)]
    energies = [compute_energy(solver)]
    lambda_times = [0.0]
    lambda1_values = [0.0]
    lambda2_values = [0.0]

    grid_axis = [(-L + 2 * L * i / (SLICE_COUNT - 1)) for i in range(SLICE_COUNT)]
    re0, im0 = sample_slice(mesh, solver, grid_axis, Z_SLICE)
    save_slice_csv(
        os.path.join(OUTPUT_DIR, "slice_z0_t_0p0.csv"),
        grid_axis,
        Z_SLICE,
        re0,
        im0,
    )

    print("=" * 80)
    print("Running Example 5.3: hydrogen-type oscillation on a periodic box")
    print("=" * 80)
    print(
        f"Parameters: T={T}, dt={DT}, N_T={n_steps}, order={ORDER}, "
        f"k={K}, global_maxh={GLOBAL_MAXH}, epsilon={EPS}, elements={mesh.ne}"
    )
    print(f"Local levels: {LOCAL_LEVELS}")
    print(f"Initial mass   = {masses[0]:.12e}")
    print(f"Initial energy = {energies[0]:.12e}")

    start = time.time()
    for n in range(solver.N_T):
        t_base = n * solver.dt
        t_end = t_base + solver.dt
        print(f"Step {n + 1}/{solver.N_T}: [{t_base:.4f}, {t_end:.4f}]")

        form = solver._build_form(t_base)
        solver._set_initial_guess_constant()
        converged, n_it = solver._newton_solve(form)
        lam1, lam2 = get_lagrange_multipliers(solver)
        solver._extrapolate_to_step_end()

        mass = compute_mass(solver)
        energy = compute_energy(solver)
        times.append(t_end)
        masses.append(mass)
        energies.append(energy)
        lambda_times.append(t_end)
        lambda1_values.append(lam1)
        lambda2_values.append(lam2)

        if (n + 1) in SNAPSHOT_STEPS:
            t_snap = SNAPSHOT_STEPS[n + 1]
            re_vals, im_vals = sample_slice(mesh, solver, grid_axis, Z_SLICE)
            tag = f"{t_snap:.1f}".replace(".", "p")
            save_slice_csv(
                os.path.join(OUTPUT_DIR, f"slice_z0_t_{tag}.csv"),
                grid_axis,
                Z_SLICE,
                re_vals,
                im_vals,
            )

        print(
            f"  converged={converged}, newton_iters={n_it}, "
            f"lambda_1={lam1:.6e}, lambda_2={lam2:.6e}, "
            f"mass={mass:.12e}, energy={energy:.12e}",
            flush=True,
        )

    elapsed = time.time() - start
    mass0 = masses[0]
    energy0 = energies[0]
    mass_err = [abs(v - mass0) for v in masses]
    energy_err = [abs(v - energy0) for v in energies]

    mass_energy_csv = os.path.join(OUTPUT_DIR, "mass_energy_history.csv")
    with open(mass_energy_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "mass", "energy", "mass_error", "energy_error"])
        for row in zip(times, masses, energies, mass_err, energy_err):
            writer.writerow(row)

    lambda_csv = os.path.join(OUTPUT_DIR, "lambda_history.csv")
    with open(lambda_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "lambda_1", "lambda_2", "abs_lambda_1", "abs_lambda_2"])
        for tval, lam1, lam2 in zip(lambda_times, lambda1_values, lambda2_values):
            writer.writerow([tval, lam1, lam2, abs(lam1), abs(lam2)])

    summary_path = os.path.join(OUTPUT_DIR, "summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Example 5.3: hydrogen-type oscillation on a periodic box\n")
        f.write("=" * 62 + "\n")
        f.write("Omega = [-5,5]^3 periodic\n")
        f.write("psi0 = pi^(-1/2) exp(-r_eps), A0 = 0, E0 = 0\n")
        f.write(f"regularization length = {EPS}; squared value in r_eps = {EPS * EPS}\n")
        f.write(f"T = {T}, dt = {DT}, N_T = {n_steps}\n")
        f.write(f"order = {ORDER}, k = {K}, global_maxh = {GLOBAL_MAXH}, elements = {mesh.ne}\n")
        f.write(f"local_levels = {LOCAL_LEVELS}\n")
        f.write(f"Initial mass = {mass0:.12e}\n")
        f.write(f"Initial energy = {energy0:.12e}\n")
        f.write(f"Max mass drift = {max(mass_err):.12e}\n")
        f.write(f"Max energy drift = {max(energy_err):.12e}\n")
        f.write(f"Max |lambda_1| = {max(abs(v) for v in lambda1_values):.12e}\n")
        f.write(f"Max |lambda_2| = {max(abs(v) for v in lambda2_values):.12e}\n")
        f.write(f"Elapsed seconds = {elapsed:.2f}\n")

    print("Saved outputs:")
    print(f"  Output dir: {OUTPUT_DIR}")
    print(f"  Mass/energy history: {mass_energy_csv}")
    print(f"  Lambda history: {lambda_csv}")
    print(f"  Summary: {summary_path}")


if __name__ == "__main__":
    main()
