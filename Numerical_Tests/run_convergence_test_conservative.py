"""Run the manufactured-solution convergence test from Example 5.1.

The source terms change the closed-system mass and energy balances. The two
constraint equations are therefore disabled for this forced test.
"""

import csv
import os
import sys

import numpy as np

sys.stdout.reconfigure(line_buffering=True)

ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(ROOT, "example51_outputs")
sys.path.append(os.path.join(os.path.dirname(ROOT), "Packages"))

from ngsolve37_compat import bootstrap_ngsolve37

bootstrap_ngsolve37()

from ngsolve import Mesh, cos, sin, x, y
from netgen.geom2d import SplineGeometry

from exact_sol.exact_sol import Exact_a_Dict, Exact_e_Dict, Exact_V_Dict, Exact_g_Dict
from ms_solver_conservative import MSGaussConservative

pi = np.pi


def exact_u_re_sin(t):
    return float(np.cos(t / 2)) * sin(pi * x / 2) * sin(pi * y / 2)


def exact_u_im_sin(t):
    return float(-np.sin(t / 2)) * sin(pi * x / 2) * sin(pi * y / 2)


def f_re_sin(t):
    S = sin(pi * x / 2) * sin(pi * y / 2)
    C = float(np.cos(pi * t))
    A1 = C * cos(pi * x / 3) * sin(pi * y / 2)
    A2 = C * sin(pi * x / 2) * cos(pi * y / 3)
    A_sq = A1 * A1 + A2 * A2
    div_A = C * (-pi / 3) * sin(pi * x / 3) * sin(pi * y / 2) + C * sin(pi * x / 2) * (-pi / 3) * sin(pi * y / 3)
    dS_dx = (pi / 2) * cos(pi * x / 2) * sin(pi * y / 2)
    dS_dy = sin(pi * x / 2) * (pi / 2) * cos(pi * y / 2)
    A_dot_gradS = A1 * dS_dx + A2 * dS_dy
    B_re = (0.5 - pi**2 / 4) * S - 0.5 * A_sq * S
    B_im = 0.5 * div_A * S + A_dot_gradS
    ct = float(np.cos(t / 2))
    st = float(np.sin(t / 2))
    return ct * B_re + st * B_im


def f_im_sin(t):
    S = sin(pi * x / 2) * sin(pi * y / 2)
    C = float(np.cos(pi * t))
    A1 = C * cos(pi * x / 3) * sin(pi * y / 2)
    A2 = C * sin(pi * x / 2) * cos(pi * y / 3)
    A_sq = A1 * A1 + A2 * A2
    div_A = C * (-pi / 3) * sin(pi * x / 3) * sin(pi * y / 2) + C * sin(pi * x / 2) * (-pi / 3) * sin(pi * y / 3)
    dS_dx = (pi / 2) * cos(pi * x / 2) * sin(pi * y / 2)
    dS_dy = sin(pi * x / 2) * (pi / 2) * cos(pi * y / 2)
    A_dot_gradS = A1 * dS_dx + A2 * dS_dy
    B_re = (0.5 - pi**2 / 4) * S - 0.5 * A_sq * S
    B_im = 0.5 * div_A * S + A_dot_gradS
    ct = float(np.cos(t / 2))
    st = float(np.sin(t / 2))
    return -st * B_re + ct * B_im


def make_mesh(L, N):
    geo = SplineGeometry()
    geo.AddRectangle((0, 0), (L, L), bcs=("bottom", "right", "top", "left"))
    return Mesh(geo.GenerateMesh(maxh=L / N))


def convergence_test(k_gauss, order, L, N_S, N_T_list, T):
    mesh = make_mesh(L, N_S)
    exact_a = Exact_a_Dict["Sch-Maxwell-sin"]
    exact_e = Exact_e_Dict["Sch-Maxwell-sin"]
    V_func = Exact_V_Dict["Sch-Maxwell-sin"]
    g_func = Exact_g_Dict["Sch-Maxwell-sin"]

    all_errors = []
    for N_T in N_T_list:
        dt = T / N_T
        print(f"\n{'=' * 64}")
        print(f"k={k_gauss}, order={order}, N_T={N_T}, dt={dt:.6f}")
        print(f"{'=' * 64}")

        solver = MSGaussConservative(
            mesh=mesh,
            order=order,
            k=k_gauss,
            dt=dt,
            N_T=N_T,
            exact_u_re=exact_u_re_sin,
            exact_u_im=exact_u_im_sin,
            exact_a=exact_a,
            exact_e=exact_e,
            V_func=V_func,
            f_re_func=f_re_sin,
            f_im_func=f_im_sin,
            g_func=g_func,
            enforce_invariants=False,
            newton_tol=1e-11,
            newton_maxiter=30,
        )
        errors = solver.solve(use_exact_init_guess=False)
        all_errors.append(errors[-1])

    print(f"\n{'=' * 84}")
    print("CONVERGENCE TABLE (constraint equations omitted for the forced test)")
    print(f"{'=' * 84}")
    print(f"{'N_T':>6}  {'dt':>10}  {'err_psi':>12}  {'rate':>6}  {'err_A':>12}  {'rate':>6}  {'err_E':>12}  {'rate':>6}")
    print("-" * 84)

    for idx, N_T in enumerate(N_T_list):
        dt = T / N_T
        ep, ea, ee = all_errors[idx]
        if idx == 0:
            print(
                f"{N_T:>6}  {dt:>10.6f}  "
                f"{ep:>12.4e}  {'--':>6}  "
                f"{ea:>12.4e}  {'--':>6}  "
                f"{ee:>12.4e}  {'--':>6}"
            )
        else:
            ep0, ea0, ee0 = all_errors[idx - 1]
            dt0 = T / N_T_list[idx - 1]
            ratio = np.log(dt0 / dt)
            rp = np.log(ep0 / ep) / ratio if ep > 0 else float("inf")
            ra = np.log(ea0 / ea) / ratio if ea > 0 else float("inf")
            re = np.log(ee0 / ee) / ratio if ee > 0 else float("inf")
            print(
                f"{N_T:>6}  {dt:>10.6f}  "
                f"{ep:>12.4e}  {rp:>6.2f}  "
                f"{ea:>12.4e}  {ra:>6.2f}  "
                f"{ee:>12.4e}  {re:>6.2f}"
            )

    return [
        {
            "k": k_gauss,
            "spatial_order": order,
            "N_T": N_T,
            "dt": T / N_T,
            "err_psi": errors[0],
            "err_A": errors[1],
            "err_E": errors[2],
        }
        for N_T, errors in zip(N_T_list, all_errors)
    ]


def write_results(rows):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, "convergence_errors.csv")
    fieldnames = ["k", "spatial_order", "N_T", "dt", "err_psi", "err_A", "err_E"]
    with open(output_path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved convergence data to: {output_path}")


if __name__ == "__main__":
    print("=" * 84)
    print("Convergence test for the Gauss finite element method")
    print("=" * 84)

    # Test 1: k=2 with cubic spatial basis functions.
    rows = convergence_test(
        k_gauss=2,
        order=3,
        L=2.0,
        N_S=20,
        N_T_list=[4, 6, 8, 10],
        T=1.0,
    )

    # Test 2: k=3 with quartic spatial basis functions.
    rows.extend(convergence_test(
        k_gauss=3,
        order=4,
        L=2.0,
        N_S=20,
        N_T_list=[4, 6, 8, 10],
        T=1.0,
    ))
    write_results(rows)
