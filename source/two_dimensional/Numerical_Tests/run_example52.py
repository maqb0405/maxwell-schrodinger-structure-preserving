"""
Example 5.2: paired constrained/unconstrained evolution, invariants and cost.
The command-line entry uses short pilot defaults; legacy_main retains the
previous field-only calculation for historical comparisons.
"""

import csv
import os
import sys
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.append(ROOT)
PACKAGES = os.path.join(os.path.dirname(ROOT), "Packages")
if PACKAGES not in sys.path:
    sys.path.append(PACKAGES)

from ngsolve37_compat import bootstrap_ngsolve37

bootstrap_ngsolve37()

from ngsolve import CF, Integrate, InnerProduct, Mesh, curl, grad, sin, sqrt, x, y
from netgen.geom2d import SplineGeometry

from ms_solver_conservative import MSGaussConservative


sys.stdout.reconfigure(line_buffering=True)


def make_mesh(L, N):
    geo = SplineGeometry()
    geo.AddRectangle((0.0, 0.0), (L, L), bcs=("bottom", "right", "top", "left"))
    return Mesh(geo.GenerateMesh(maxh=L / N))


def psi0_re(t):
    return 2.0 * sqrt(CF(2.0)) * sin(np.pi * x) * sin(np.pi * y)


def psi0_im(t):
    return CF(0.0)


def A0(t):
    return CF((10.0 * x * y * (1.0 - y), 10.0 * x * y * (1.0 - x)))


def E0(t):
    return CF((0.0, 0.0))


def V0(t):
    return CF(0.0)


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


def sample_scalar_field(mesh, eval_fn, xs, ys):
    data = np.zeros((len(ys), len(xs)))
    for iy, yval in enumerate(ys):
        for ix, xval in enumerate(xs):
            data[iy, ix] = eval_fn(mesh(float(xval), float(yval)))
    return data


def capture_fields(mesh, solver, xs, ys):
    rho = sample_scalar_field(
        mesh, lambda p: float(solver.ure_n(p)) ** 2 + float(solver.uim_n(p)) ** 2, xs, ys
    )
    amag = sample_scalar_field(
        mesh, lambda p: np.hypot(*map(float, solver.A_n(p))), xs, ys
    )
    emag = sample_scalar_field(
        mesh, lambda p: np.hypot(*map(float, solver.E_n(p))), xs, ys
    )
    return rho, amag, emag


def save_snapshot_figure(output_path, times, rho_frames, a_frames, e_frames, extent):
    fig, axes = plt.subplots(3, len(times), figsize=(3.8 * len(times), 9.2))
    rows = [
        (r"$|\psi_h|^2$", rho_frames, "viridis"),
        (r"$|A_h|$", a_frames, "magma"),
        (r"$|E_h|$", e_frames, "plasma"),
    ]

    for row_idx, (row_title, frames, cmap) in enumerate(rows):
        vmax = max(float(np.max(frame)) for frame in frames)
        vmax = vmax if vmax > 0 else 1.0
        for col_idx, tval in enumerate(times):
            ax = axes[row_idx, col_idx]
            im = ax.imshow(
                frames[col_idx],
                origin="lower",
                extent=extent,
                cmap=cmap,
                aspect="equal",
                vmin=0.0,
                vmax=vmax,
            )
            ax.set_title(f"t = {tval:.2f}")
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            if col_idx == 0:
                ax.text(
                    -0.32,
                    0.5,
                    row_title,
                    transform=ax.transAxes,
                    rotation=90,
                    va="center",
                    ha="center",
                    fontsize=12,
                )

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_error_figure(output_path, times, mass_err, energy_err):
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 7.2), sharex=True)

    axes[0].plot(times, np.maximum(mass_err, 1e-18), color="#1565c0", marker="o", linewidth=1.8)
    axes[0].set_yscale("log")
    axes[0].set_ylabel(r"$|M(t)-M(0)|$")
    axes[0].set_title("Mass Error")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(times, np.maximum(energy_err, 1e-18), color="#ef6c00", marker="s", linewidth=1.8)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("t")
    axes[1].set_ylabel(r"$|E(t)-E(0)|$")
    axes[1].set_title("Energy Error")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def get_lagrange_multipliers(solver):
    if not solver.enforce_invariants:
        return 0.0, 0.0
    comp = solver._get_gfu_components()
    k = solver.k
    lam1_vec = comp[4 * k].vec.FV().NumPy()
    lam2_vec = comp[4 * k + 1].vec.FV().NumPy()
    return float(lam1_vec[0]), float(lam2_vec[0])


def legacy_main():
    output_dir = os.path.join(ROOT, "example52_outputs")
    os.makedirs(output_dir, exist_ok=True)

    L = 1.0
    N_S = 24
    order = 1
    k_gauss = 2
    T = 1.0
    dt = 0.025
    N_T = int(round(T / dt))
    sample_count = 141
    snapshot_steps = {0: 0.0, 10: 0.25, 20: 0.50, 30: 0.75, 40: 1.00}

    mesh = make_mesh(L, N_S)
    solver = MSGaussConservative(
        mesh=mesh,
        order=order,
        k=k_gauss,
        dt=dt,
        N_T=N_T,
        exact_u_re=psi0_re,
        exact_u_im=psi0_im,
        exact_a=A0,
        exact_e=E0,
        V_func=V0,
        f_re_func=None,
        f_im_func=None,
        g_func=None,
        enforce_invariants=True,
        newton_tol=1e-10,
        newton_maxiter=100,
    )

    xs = np.linspace(0.0, L, sample_count)
    ys = np.linspace(0.0, L, sample_count)
    extent = [0.0, L, 0.0, L]

    snapshot_times = []
    rho_frames = []
    a_frames = []
    e_frames = []

    times = [0.0]
    masses = [compute_mass(solver)]
    energies = [compute_energy(solver)]
    lambda_times = [0.0]
    lambda1_values = [0.0]
    lambda2_values = [0.0]
    rho0, a0, e0 = capture_fields(mesh, solver, xs, ys)
    snapshot_times.append(0.0)
    rho_frames.append(rho0)
    a_frames.append(a0)
    e_frames.append(e0)

    print("=" * 80)
    print("Running Example 5.2: two-dimensional conservation test")
    print("=" * 80)
    print(
        f"Parameters: Omega=(0,1)^2, T={T}, dt={dt}, N_T={N_T}, "
        f"order={order}, k={k_gauss}, N_S={N_S}, elements={mesh.ne}"
    )
    print(f"Initial mass   = {masses[0]:.12e}")
    print(f"Initial energy = {energies[0]:.12e}")

    start = time.time()
    for n in range(solver.N_T):
        t_base = n * solver.dt
        t_end = t_base + solver.dt
        print(f"Step {n+1}/{solver.N_T}: [{t_base:.4f}, {t_end:.4f}]", flush=True)

        form = solver._build_form(t_base)
        solver._set_initial_guess_constant()
        converged, n_it = solver._newton_solve(form)
        if not converged:
            raise RuntimeError(
                f"Example 5.2: Newton failed on [{t_base}, {t_end}]: "
                f"{solver.last_newton_result['reason']}, "
                f"residual={solver.last_newton_result['residual_norm']:.6e}"
            )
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

        if (n + 1) in snapshot_steps:
            rho, amag, emag = capture_fields(mesh, solver, xs, ys)
            snapshot_times.append(snapshot_steps[n + 1])
            rho_frames.append(rho)
            a_frames.append(amag)
            e_frames.append(emag)

        print(
            f"  Step {n+1} done: converged={converged}, newton_iters={n_it}, "
            f"lambda_1={lam1:.6e}, lambda_2={lam2:.6e}, "
            f"mass={mass:.12e}, energy={energy:.12e}",
            flush=True,
        )

    elapsed = time.time() - start

    mass0 = masses[0]
    energy0 = energies[0]
    mass_err = np.abs(np.array(masses) - mass0)
    energy_err = np.abs(np.array(energies) - energy0)

    montage_path = os.path.join(output_dir, "example52_evolution.png")
    error_path = os.path.join(output_dir, "example52_mass_energy_error.png")
    csv_path = os.path.join(output_dir, "mass_energy_history.csv")
    lambda_csv_path = os.path.join(output_dir, "lambda_history.csv")
    summary_path = os.path.join(output_dir, "run_summary.txt")

    save_snapshot_figure(montage_path, snapshot_times, rho_frames, a_frames, e_frames, extent)
    save_error_figure(error_path, times, mass_err, energy_err)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "mass", "energy", "mass_error", "energy_error"])
        for row in zip(times, masses, energies, mass_err, energy_err):
            writer.writerow(row)

    with open(lambda_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "lambda_1", "lambda_2", "abs_lambda_1", "abs_lambda_2"])
        for tval, lam1, lam2 in zip(lambda_times, lambda1_values, lambda2_values):
            writer.writerow([tval, lam1, lam2, abs(lam1), abs(lam2)])

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Example 5.2: two-dimensional conservation test\n")
        f.write("=====================================\n")
        f.write("Omega = (0,1)^2, homogeneous Dirichlet for psi, A x n = 0\n")
        f.write(
            f"Parameters: T={T}, dt={dt}, N_T={N_T}, order={order}, "
            f"k={k_gauss}, N_S={N_S}, elements={mesh.ne}\n"
        )
        f.write(f"Snapshot times: {snapshot_times}\n")
        f.write(f"Initial mass: {mass0:.12e}\n")
        f.write(f"Initial energy: {energy0:.12e}\n")
        f.write(f"Max mass drift: {np.max(mass_err):.12e}\n")
        f.write(f"Max energy drift: {np.max(energy_err):.12e}\n")
        f.write(f"Max |lambda_1|: {np.max(np.abs(lambda1_values)):.12e}\n")
        f.write(f"Max |lambda_2|: {np.max(np.abs(lambda2_values)):.12e}\n")
        f.write(f"Elapsed seconds: {elapsed:.2f}\n")

    print(f"Saved montage to: {montage_path}")
    print(f"Saved error figure to: {error_path}")
    print(f"Saved history to: {csv_path}")
    print(f"Saved lambda history to: {lambda_csv_path}")
    print(f"Saved summary to: {summary_path}")


def main(argv=None):
    from run_revision_tests import main as run_study
    return run_study(argv, paper_example="52")


if __name__ == "__main__":
    sys.exit(main())
