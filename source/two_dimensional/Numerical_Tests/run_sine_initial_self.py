"""Self-convergence for the unforced system using the old sine profiles at t=0.

The profiles are INITIAL DATA ONLY. No exact evolution or forcing is prescribed.
Both original mass/energy constraints are active. Only final fields are saved.
"""

import argparse
import contextlib
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from ngsolve37_compat import bootstrap_ngsolve37

bootstrap_ngsolve37()
import ngsolve as ng
import numpy as np
from netgen.geom2d import SplineGeometry
from ms_solver_conservative import MSGaussConservative
from revision_diagnostics import current_fields, field_errors, invariants
from run_revision_tests import initialize_stages, positive_float, positive_int, step_count
from run_example51_self import (atomic_json, atomic_npz, case_name,
                               checkpoint_metadata, digest, load_fields, read_json, save_csv)

ROOT = Path(__file__).resolve().parent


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


def prepare(args):
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    paths = [ROOT / name for name in (
        "run_sine_initial_self.py", "run_example51_self.py", "ms_solver_conservative.py",
        "newton_iteration.py", "revision_diagnostics.py", "run_revision_tests.py", "ngsolve37_compat.py")]
    paths.extend(sorted((ROOT.parent / "Packages" / "gauss_quadrature").glob("*.py")))
    settings = dict(problem="unforced_sine_initial_data", domain_length=2.0,
                    N_s=args.Ns, maxh=2.0 / args.Ns, T=args.T, k=args.k,
                    spatial_order=1, time_steps=args.dt, newton_tolerance=args.tol,
                    newton_limit=args.maxiter, threads=args.threads,
                    enforce_invariants=True, source_terms=False, exact_solution=None,
                    initial_guess="unconstrained_prediction_then_constrained_solve",
                    source_sha256={str(p.relative_to(ROOT.parent)): digest(p) for p in paths})
    ng.SetNumThreads(args.threads)
    if (output / "configuration.json").exists():
        config = read_json(output / "configuration.json")
        if config["settings"] != settings or digest(output / "mesh.vol") != config["mesh_sha256"]:
            raise ValueError("Settings, source or mesh changed; choose a new output directory")
        mesh = ng.Mesh(str(output / "mesh.vol"))
    else:
        geo = SplineGeometry()
        geo.AddRectangle((0, 0), (2, 2), bcs=("bottom", "right", "top", "left"))
        mesh = ng.Mesh(geo.GenerateMesh(maxh=2.0 / args.Ns))
        mesh.ngmesh.Save(str(output / "mesh.vol"))
        config = dict(settings=settings, elements=mesh.ne, vertices=mesh.nv,
                      mesh_sha256=digest(output / "mesh.vol"), python=sys.version,
                      ngsolve=ng.__version__, numpy=np.__version__, save_final_only=True,
                      initial_data="psi=sin(pi*x/2)*sin(pi*y/2); A=(cos(pi*x/3)*sin(pi*y/2), sin(pi*x/2)*cos(pi*y/3)); E=0; V=0",
                      interpretation="Initial profiles only; no e^(-it/2) or cos(pi*t) evolution is imposed.")
        atomic_json(output / "configuration.json", config)
    return output, mesh, config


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
            prediction = initialize_stages(method, n * dt, "unconstrained")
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


def analyze(output, mesh, args):
    h1, hc = ng.H1(mesh, order=1, dirichlet=".*"), ng.HCurl(mesh, order=1, dirichlet=".*")
    values, summaries = {}, []
    for dt in args.dt:
        directory = output / case_name(args.k, dt)
        final = directory / "final_fields.npz"
        if not final.exists():
            continue
        saved = checkpoint_metadata(final)
        summary, rows = saved["summary"], saved["history"]
        assert summary["status"] == "completed" and len(rows) == step_count(args.T, dt)
        for n, row in enumerate(rows, 1):
            assert row["step"] == n and row["converged"] and math.isclose(row["time"], n * dt)
            for key in ("prediction", "newton"):
                assert row[key]["converged"]
                assert 0 <= row[key]["residual_norm"] <= args.tol
                assert 0 <= row[key]["step_norm"] <= args.tol
        save_csv(directory / "steps.csv", [{k: v for k, v in r.items()
                  if k not in ("prediction", "newton")} for r in rows])
        fields = tuple(ng.GridFunction(space) for space in (h1, h1, hc, hc))
        load_fields(final, fields)
        values[dt] = fields
        summaries.append(summary)
    differences, orders = [], []
    for left, right in zip(args.dt[:-1], args.dt[1:]):
        if left not in values or right not in values:
            continue
        errors = field_errors(values[left], values[right], mesh, 16)
        check = field_errors(values[left], values[right], mesh, 12)
        assert all(math.isclose(errors[key], check[key], rel_tol=1e-8, abs_tol=1e-15) for key in errors)
        differences.append(dict(k=args.k, coarse_dt=left, fine_dt=right,
                               **{"difference_" + name: errors["error_" + name] for name in ("psi", "A", "E")}))
    by_dt = {row["coarse_dt"]: row for row in differences}
    for a, b, c in zip(args.dt[:-2], args.dt[1:-1], args.dt[2:]):
        if a in by_dt and b in by_dt:
            orders.append(dict(k=args.k, dt1=a, dt2=b, dt3=c,
                **{"rate_" + name: math.log(by_dt[a]["difference_" + name] /
                                            by_dt[b]["difference_" + name], 2) for name in ("psi", "A", "E")}))
    atomic_json(output / "results.json", dict(completed_runs=len(summaries), expected_runs=len(args.dt),
                runs=summaries, differences=differences, orders=orders, reference_solution=None,
                source_terms=False, enforce_invariants=True))
    if differences:
        save_csv(output / "differences.csv", differences)
    if orders:
        save_csv(output / "orders.csv", orders)
        for row in orders:
            print("SELF ORDER " + json.dumps(row), flush=True)


def worker(args, config, dt):
    output = Path(args.output).resolve()
    with (output / (case_name(args.k, dt) + ".log")).open("a", encoding="utf-8", buffering=1) as stream:
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            ng.SetNumThreads(args.threads)
            return run_case(ng.Mesh(str(output / "mesh.vol")), args, config, dt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--Ns", type=positive_float, default=8)
    parser.add_argument("--T", type=positive_float, default=1.0)
    parser.add_argument("--k", type=int, choices=(2, 3), default=2)
    parser.add_argument("--dt", nargs="+", type=positive_float, default=[0.01, 0.005, 0.0025, 0.00125])
    parser.add_argument("--tol", type=positive_float, default=1e-10)
    parser.add_argument("--maxiter", type=positive_int, default=60)
    parser.add_argument("--threads", type=positive_int, default=1)
    parser.add_argument("--jobs", type=positive_int, default=4)
    parser.add_argument("--output", required=True)
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    args.dt = sorted(set(args.dt), reverse=True)
    if len(args.dt) < 3 or any(not math.isclose(a / b, 2) for a, b in zip(args.dt[:-1], args.dt[1:])):
        parser.error("Use at least three successively halved time steps")
    for dt in args.dt:
        step_count(args.T, dt)
    output, mesh, config = prepare(args)
    print("MESH elements={} vertices={}; NO SOURCES; BOTH MULTIPLIERS ACTIVE".format(mesh.ne, mesh.nv), flush=True)
    if not args.analyze_only:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            pending = {pool.submit(worker, args, config, dt): dt for dt in sorted(args.dt)}
            for task in as_completed(pending):
                record = task.result()
                print("CASE COMPLETE dt={} steps={}".format(record["dt"], record["completed_steps"]), flush=True)
                analyze(output, mesh, args)
    analyze(output, mesh, args)
    print("STUDY FINISHED", flush=True)


if __name__ == "__main__":
    main()
