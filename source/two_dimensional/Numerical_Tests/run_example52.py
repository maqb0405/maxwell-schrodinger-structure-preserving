"""Initial fields and snapshot sampling for Example 5.2."""

from types import SimpleNamespace

import numpy as np
from ngsolve37_compat import bootstrap_ngsolve37

bootstrap_ngsolve37()
from ngsolve import CF, sin, sqrt, x, y


def run_options(config):
    """Use the same per-phase Newton limit for all Example 5.2 reruns."""
    keys = ("T", "dt", "order", "k", "tol", "guess", "threads",
            "bonus_intorder", "samples", "diagnostic_order", "snapshot_points", "snapshot_times")
    return SimpleNamespace(maxiter=60, **{key: config["options"][key] for key in keys})


def initial_data():
    return dict(exact_u_re=psi0_re, exact_u_im=psi0_im, exact_a=A0, exact_e=E0, V_func=V0)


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
