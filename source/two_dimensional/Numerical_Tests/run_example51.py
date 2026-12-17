"""Example 5.1: unforced evolution from the prescribed sine profiles."""

import time
from pathlib import Path

from ngsolve37_compat import bootstrap_ngsolve37

bootstrap_ngsolve37()
import ngsolve as ng
import numpy as np
from ms_solver_conservative import MSGaussConservative
from field_diagnostics import current_fields, invariants
from field_io import atomic_json, atomic_npz, case_name, checkpoint_metadata
from time_steps import initialize_stages, step_count


def psi0_re(t):
    return ng.sin(np.pi * ng.x / 2) * ng.sin(np.pi * ng.y / 2)


def zero(t):
    return ng.CF(0.0)


def A0(t):
    return ng.CF((ng.cos(np.pi * ng.x / 3) * ng.sin(np.pi * ng.y / 2),
                  ng.sin(np.pi * ng.x / 2) * ng.cos(np.pi * ng.y / 3)))


def E0(t):
    return ng.CF((0.0, 0.0))


def initial_data():
    return dict(exact_u_re=psi0_re, exact_u_im=zero, exact_a=A0, exact_e=E0,
                V_func=zero, f_re_func=None, f_im_func=None, g_func=None)


def run_case(mesh, args, config, dt):
    directory = Path(args.output).resolve() / case_name(args.k, dt)
    directory.mkdir(exist_ok=True)
    final = directory / "final_fields.npz"
    spec = dict(settings=config["settings"], mesh_sha256=config["mesh_sha256"], dt=dt)
    if final.exists():
        saved = checkpoint_metadata(final)
        if saved["spec"] != spec or saved["summary"]["status"] != "completed":
            raise ValueError("Incompatible saved final result")
        return saved["summary"]
    count = step_count(args.T, dt)
    method = MSGaussConservative(mesh=mesh, order=1, k=args.k, dt=dt, N_T=count,
                                 enforce_invariants=True, newton_tol=args.tol,
                                 newton_maxiter=args.maxiter, **initial_data())
    assert method.enforce_invariants and method.f_re_func is None and method.f_im_func is None
    assert method.g_func is None and len(method._get_gfu_components()) == 4 * args.k + 2
    mass0, energy0 = invariants(current_fields(method), mesh, zero(0), 12)
    rows = []
    summary = dict(status="running", k=args.k, dt=dt, T=args.T, spatial_order=1,
                   completed_steps=0, requested_steps=count, final_time=0.0,
                   unknowns=method.fes.ndof, free_unknowns=sum(method.fes.FreeDofs()),
                   initial_mass=mass0, initial_energy=energy0, method_wall_seconds=0.0,
                   max_mass_defect=0.0, max_energy_defect=0.0, max_lambda1=0.0, max_lambda2=0.0)
    try:
        for n in range(count):
            start = time.perf_counter()
            prediction = initialize_stages(method, n * dt)
            if prediction is None or not prediction["converged"]:
                raise RuntimeError("Prediction failed at step {}".format(n + 1))
            ok, iterations = method._newton_solve(method._build_form(n * dt))
            record = method.last_newton_result
            if not ok:
                raise RuntimeError("Constrained iteration failed at step {}".format(n + 1))
            for result in (prediction, record):
                if not (0 <= result["residual_norm"] <= args.tol and 0 <= result["step_norm"] <= args.tol):
                    raise RuntimeError("Stopping tests not satisfied")
            components = method._get_gfu_components()
            lambda1 = float(components[4 * args.k].vec.FV().NumPy()[0])
            lambda2 = float(components[4 * args.k + 1].vec.FV().NumPy()[0])
            method._extrapolate_to_step_end()
            elapsed = time.perf_counter() - start
            mass, energy = invariants(current_fields(method), mesh, zero(0), 12)
            row = dict(step=n + 1, time=(n + 1) * dt, converged=True, iterations=iterations,
                       residual_norm=record["residual_norm"], step_norm=record["step_norm"],
                       lambda1=lambda1, lambda2=lambda2, mass=mass, energy=energy,
                       mass_defect=mass - mass0, energy_defect=energy - energy0,
                       method_wall_seconds=elapsed, prediction=prediction, newton=record)
            rows.append(row)
            summary.update(completed_steps=n + 1, final_time=(n + 1) * dt,
                           method_wall_seconds=summary["method_wall_seconds"] + elapsed,
                           max_mass_defect=max(summary["max_mass_defect"], abs(mass - mass0)),
                           max_energy_defect=max(summary["max_energy_defect"], abs(energy - energy0)),
                           max_lambda1=max(summary["max_lambda1"], abs(lambda1)),
                           max_lambda2=max(summary["max_lambda2"], abs(lambda2)))
            print("DONE {} step={}/{} t={:.6g} Newton={} elapsed={:.2f}s".format(
                directory.name, n + 1, count, (n + 1) * dt, iterations, elapsed), flush=True)
        summary["status"] = "completed"
        atomic_npz(final, current_fields(method), dict(spec=spec, summary=summary, history=rows))
        atomic_json(directory / "summary.json", summary)
    except BaseException as error:
        atomic_json(directory / "failure.json", dict(error=str(error), completed_steps=len(rows),
                    note="Final-only saving: unfinished intermediate fields were not saved."))
        raise
    return summary
