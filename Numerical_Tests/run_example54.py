"""
Example 5.4: three-dimensional double-wavepacket interaction.

This script generates the data used by the Example 5.4 figures:
- density snapshots for the |psi|=0.10 isosurface plot,
- mass and energy histories,
- Lagrange multiplier histories.

Outputs are written to:
    example54_outputs/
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

from ngsolve import CF, InnerProduct, Integrate, Mesh, cos, curl, exp, grad, sin, x, y, z
from netgen.csg import CSGeometry, OrthoBrick, Pnt

from ms_solver_conservative import MSGaussConservative


sys.stdout.reconfigure(line_buffering=True)

L = 5.0
SHIFT = 2.0
KAPPA = 1.0e-2

T = 1.5
DT = 0.1
ORDER = 1
K = 1
MAXH = 0.5
SAMPLE_COUNT = 26

OUTPUT_DIR = os.path.join(ROOT, "example54_outputs")
SNAPSHOT_STEPS = {
    0: 0.0,
    3: 0.3,
    7: 0.7,
    10: 1.0,
}


def make_mesh(half_width, maxh):
    geo = CSGeometry()
    geo.Add(
        OrthoBrick(
            Pnt(-half_width, -half_width, -half_width),
            Pnt(half_width, half_width, half_width),
        ).bc("outer")
    )
    return Mesh(geo.GenerateMesh(maxh=maxh))


def amplitude():
    return exp(-(x + SHIFT) * (x + SHIFT) - y * y - z * z) + exp(
        -(x - SHIFT) * (x - SHIFT) - y * y - z * z
    )


def phase():
    return KAPPA * (x * x + y + z)


def psi0_re(t):
    return amplitude() * cos(phase())


def psi0_im(t):
    return amplitude() * sin(phase())


def A0(t):
    return CF(
        (
            exp((x * x - 25.0) * y * y * z * z),
            exp(x * x * (y * y - 25.0) * z * z),
            exp(x * x * y * y * (z * z - 25.0)),
        )
    )


def zero_vec(t):
    return CF((0, 0, 0))


def zero_scalar(t):
    return CF(0)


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
    total = 0.5 * (grad_part + A_sq * psi_sq + coupling) + 0.5 * field_part
    return float(Integrate(total, solver.mesh, order=2 * solver.order + 4))


def sample_psi_sq(mesh, solver, coords):
    values = []
    for px, py, pz in coords:
        p = mesh(float(px), float(py), float(pz))
        values.append(float(solver.ure_n(p)) ** 2 + float(solver.uim_n(p)) ** 2)
    return values


def get_lagrange_multipliers(solver):
    comp = solver._get_gfu_components()
    lam1 = float(comp[4 * solver.k].vec.FV().NumPy()[0])
    lam2 = float(comp[4 * solver.k + 1].vec.FV().NumPy()[0])
    return lam1, lam2


def save_snapshot_csv(path, coords, values):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["x", "y", "z", "psi_sq"])
        for (px, py, pz), val in zip(coords, values):
            writer.writerow([px, py, pz, val])


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    n_steps = int(round(T / DT))
    mesh = make_mesh(L, MAXH)
    solver = MSGaussConservative(
        mesh=mesh,
        order=ORDER,
        k=K,
        dt=DT,
        N_T=n_steps,
        exact_u_re=psi0_re,
        exact_u_im=psi0_im,
        exact_a=A0,
        exact_e=zero_vec,
        V_func=zero_scalar,
        f_re_func=None,
        f_im_func=None,
        g_func=None,
        enforce_invariants=True,
        newton_tol=1.0e-10,
        newton_maxiter=60,
    )

    grid_axis = [(-L + 2.0 * L * i / (SAMPLE_COUNT - 1)) for i in range(SAMPLE_COUNT)]
    coords = [(a, b, c) for a in grid_axis for b in grid_axis for c in grid_axis]

    times = [0.0]
    masses = [compute_mass(solver)]
    energies = [compute_energy(solver)]
    lambda_times = [0.0]
    lambda1_values = [0.0]
    lambda2_values = [0.0]

    initial_snapshot = sample_psi_sq(mesh, solver, coords)
    save_snapshot_csv(
        os.path.join(OUTPUT_DIR, "psi_sq_snapshot_t_0p00.csv"),
        coords,
        initial_snapshot,
    )

    print("=" * 80)
    print("Running Example 5.4: 3D double-wavepacket interaction")
    print("=" * 80)
    print(
        f"Parameters: box=[-{L},{L}]^3, T={T}, dt={DT}, N_T={n_steps}, "
        f"order={ORDER}, k={K}, maxh={MAXH}, sample_count={SAMPLE_COUNT}, elements={mesh.ne}"
    )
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
            time_tag = f"{t_snap:.2f}".replace(".", "p")
            save_snapshot_csv(
                os.path.join(OUTPUT_DIR, f"psi_sq_snapshot_t_{time_tag}.csv"),
                coords,
                sample_psi_sq(mesh, solver, coords),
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
        for row in zip(lambda_times, lambda1_values, lambda2_values):
            tval, lam1, lam2 = row
            writer.writerow([tval, lam1, lam2, abs(lam1), abs(lam2)])

    summary_path = os.path.join(OUTPUT_DIR, "run_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Example 5.4: 3D double-wavepacket interaction\n")
        f.write("=" * 52 + "\n")
        f.write(f"T = {T}, dt = {DT}, N_T = {n_steps}\n")
        f.write(f"order = {ORDER}, k = {K}, maxh = {MAXH}, sample_count = {SAMPLE_COUNT}\n")
        f.write(f"elements = {mesh.ne}\n")
        f.write(f"initial mass = {mass0:.12e}\n")
        f.write(f"initial energy = {energy0:.12e}\n")
        f.write(f"max mass drift = {max(mass_err):.12e}\n")
        f.write(f"max energy drift = {max(energy_err):.12e}\n")
        f.write(f"max |lambda_1| = {max(abs(v) for v in lambda1_values):.12e}\n")
        f.write(f"max |lambda_2| = {max(abs(v) for v in lambda2_values):.12e}\n")
        f.write(f"elapsed_seconds = {elapsed:.2f}\n")

    print("\nSaved outputs:")
    print(f"  Output dir: {OUTPUT_DIR}")
    print(f"  Mass/energy history: {mass_energy_csv}")
    print(f"  Lambda history: {lambda_csv}")
    print(f"  Summary: {summary_path}")


if __name__ == "__main__":
    main()
