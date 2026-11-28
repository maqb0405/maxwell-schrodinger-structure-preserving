"""Short, separately saved experiments addressing the numerical review comments."""

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
import platform
import sys
import time
from datetime import datetime
from types import SimpleNamespace

from ngsolve37_compat import bootstrap_ngsolve37

bootstrap_ngsolve37()

import ngsolve
import numpy as np
from ms_solver_conservative import MSGaussConservative
from ms_solver_conservative_periodic_fixed import MSGaussConservativePeriodic
from revision_diagnostics import (
    GaussDiagnostic, current_fields, field_errors, interval_fields, invariants,
)

ROOT = os.path.dirname(os.path.abspath(__file__))


def positive_float(value):
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("Expected a positive finite number")
    return result


def positive_int(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return result


def step_count(final_time, dt):
    count = round(final_time / dt)
    if count < 1 or not math.isclose(count * dt, final_time, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError("Each dt must divide T exactly; the last step is not silently changed")
    return count


def clean_json(value):
    if isinstance(value, dict):
        return {key: clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(clean_json(data), stream, indent=2, allow_nan=False)
        stream.write("\n")


class Rows:
    def __init__(self, path):
        self.stream = open(path, "w", newline="", encoding="utf-8")
        self.writer = None

    def append(self, row):
        if self.writer is None:
            self.writer = csv.DictWriter(self.stream, fieldnames=list(row))
            self.writer.writeheader()
        self.writer.writerow(row)
        self.stream.flush()

    def close(self):
        self.stream.close()


def prepare_case(args):
    module = importlib.import_module("run_example" + args.case)
    periodic = args.case == "53"
    if args.case == "52":
        maxh = (1.0 / 24 if args.mesh == "manuscript" else 0.25)
        maxh = args.maxh or maxh
        mesh = module.make_mesh(1.0, 1.0 / maxh)
        initial = dict(exact_u_re=module.psi0_re, exact_u_im=module.psi0_im,
                       exact_a=module.A0, exact_e=module.E0, V_func=module.V0)
        levels = []
    elif periodic:
        maxh = args.maxh or (module.GLOBAL_MAXH if args.mesh == "manuscript" else 4.0)
        levels = module.LOCAL_LEVELS if args.mesh == "manuscript" else []
        mesh = module.make_periodic_mesh_localref(module.L, maxh, levels)
        initial = dict(exact_u_re=module.psi0_re, exact_u_im=module.psi0_im,
                       exact_a=module.zero_vec, exact_e=module.zero_vec, V_func=module.V_func)
    else:
        maxh = args.maxh or (module.MAXH if args.mesh == "manuscript" else 4.0)
        mesh = module.make_mesh(module.L, maxh)
        levels = []
        initial = dict(exact_u_re=module.psi0_re, exact_u_im=module.psi0_im,
                       exact_a=module.A0, exact_e=module.zero_vec, V_func=module.zero_scalar)
    return mesh, initial, periodic, {
        "maxh": maxh, "local_levels": levels, "elements": mesh.ne,
        "default_k": 1 if args.case == "54" else 2,
        "physical_data": "Unchanged functions imported from run_example" + args.case + ".py",
        "mesh_profile": args.mesh,
    }


def initialize_stages(method, t0, guess):
    method._set_initial_guess_constant()
    if guess == "constant" or not method.enforce_invariants:
        return None
    initial = {name: getattr(method, name) for name in (
        "exact_u_re", "exact_u_im", "exact_a", "exact_e", "V_func",
        "f_re_func", "f_im_func", "g_func")}
    predictor = type(method)(mesh=method.mesh, order=method.order, k=method.k,
                             dt=method.dt, N_T=1, enforce_invariants=False,
                             newton_tol=method.newton_tol, newton_maxiter=method.newton_maxiter,
                             bonus_intorder=method.bio, **initial)
    for target, previous in zip(current_fields(predictor), current_fields(method)):
        target.vec.data = previous.vec
    predictor._set_initial_guess_constant()
    ok, _ = predictor._newton_solve(predictor._build_form(t0))
    if ok:
        for target, value in zip(method._get_gfu_components()[:4 * method.k],
                                  predictor._get_gfu_components()):
            target.vec.data = value.vec
    return predictor.last_newton_result


def save_snapshot(mesh, fields, time_value, points, directory, index):
    from run_example52 import capture_fields

    coordinates = np.linspace(0.0, 1.0, points)
    state = SimpleNamespace(**dict(zip(("ure_n", "uim_n", "A_n", "E_n"), fields)))
    density, a_magnitude, e_magnitude = capture_fields(mesh, state, coordinates, coordinates)
    if not all(np.isfinite(values).all() for values in (density, a_magnitude, e_magnitude)):
        raise ValueError("Nonfinite field values in a requested snapshot")
    name = "fields_{:04d}.npz".format(index)
    np.savez_compressed(os.path.join(directory, name), time=time_value,
                        x=coordinates, y=coordinates, density=density,
                        A_magnitude=a_magnitude, E_magnitude=e_magnitude)
    return dict(time=time_value, file=name)


def run_one(mesh, initial, periodic, args, degree, dt, constrained, directory,
            capture_snapshots=True):
    steps = [dt] * step_count(args.T, dt)
    os.mkdir(directory)
    rows = Rows(os.path.join(directory, "invariants.csv"))
    gauss_rows = None if args.skip_gauss else Rows(os.path.join(directory, "gauss.csv"))
    step_rows = Rows(os.path.join(directory, "steps.csv"))
    iteration_rows = Rows(os.path.join(directory, "newton_iterations.csv"))
    summary = {
        "status": "started", "constrained": constrained, "k": degree,
        "space_order": args.order, "dt": dt, "T": args.T,
        "requested_steps": len(steps), "completed_steps": 0,
        "time_steps": steps, "final_step_dt": steps[-1],
        "uniform_time_grid": all(math.isclose(step, dt) for step in steps),
        "newton_tolerance": args.tol, "newton_limit": args.maxiter,
        "initial_guess": args.guess,
        "gauss_diagnostic": not args.skip_gauss,
        "method_wall_seconds": 0.0, "method_cpu_seconds": 0.0,
        "diagnostic_wall_seconds": 0.0,
        "field_output_wall_seconds": 0.0, "snapshots": [],
        "max_node_mass_defect": 0.0, "max_node_energy_defect": 0.0,
        "max_internal_mass_defect": 0.0, "max_internal_energy_defect": 0.0,
        "max_energy_quadrature_gap": 0.0, "max_node_energy_higher_order_defect": 0.0,
        "newton_counts": [], "damped_iterations": 0,
    }
    method = None
    snapshot_times = sorted(set(args.snapshot_times or [])) if capture_snapshots else []
    snapshot_index = 0
    try:
        start = time.perf_counter()
        cls = MSGaussConservativePeriodic if periodic else MSGaussConservative
        method = cls(mesh=mesh, order=args.order, k=degree, dt=dt,
                     N_T=summary["requested_steps"], enforce_invariants=constrained,
                     newton_tol=args.tol, newton_maxiter=args.maxiter,
                     bonus_intorder=args.bonus_intorder, **initial)
        summary["form_bonus_integration_order"] = method.bio
        summary["initialization_wall_seconds"] = time.perf_counter() - start
        summary["unknowns"] = method.fes.ndof
        summary["free_unknowns"] = sum(method.fes.FreeDofs())
        # Sufficient for the polynomial invariant terms on affine elements;
        # the nonpolynomial potential in 5.3 still needs a quadrature study.
        quadrature = args.diagnostic_order or (4 * (args.order + 1) + 4)
        summary["diagnostic_integration_order"] = quadrature
        check_order = quadrature + 4
        summary["energy_check_integration_order"] = check_order
        start = time.perf_counter()
        gauss = None if args.skip_gauss else GaussDiagnostic(method, periodic, quadrature)
        mass0, energy0 = invariants(current_fields(method), mesh, initial["V_func"](0), quadrature)
        _, energy_check0 = invariants(current_fields(method), mesh, initial["V_func"](0), check_order)
        summary.update(initial_mass=mass0, initial_energy=energy0, initial_energy_higher_order=energy_check0)
        summary["max_energy_quadrature_gap"] = abs(energy_check0 - energy0)
        rows.append(dict(step=0, fraction=0.0, time=0.0, location="node", mass=mass0,
                         energy=energy0, mass_defect=0.0, energy_defect=0.0,
                         scaled_mass_defect=0.0, scaled_energy_defect=0.0,
                         energy_higher_order=energy_check0, energy_higher_order_defect=0.0,
                         energy_quadrature_gap=energy_check0 - energy0))
        if gauss is not None:
            gauss_rows.append(dict(step=0, time=0.0, **gauss.evaluate(current_fields(method))))
        summary["diagnostic_wall_seconds"] += time.perf_counter() - start
        if snapshot_times and snapshot_times[0] == 0:
            start = time.perf_counter()
            summary["snapshots"].append(save_snapshot(
                mesh, current_fields(method), 0.0, args.snapshot_points, directory, snapshot_index))
            snapshot_index += 1
            summary["field_output_wall_seconds"] += time.perf_counter() - start

        for n, dt in enumerate(steps):
            t0, end_time = n * dt, (n + 1) * dt
            start, cpu_start = time.perf_counter(), time.process_time()
            prediction = initialize_stages(method, t0, args.guess)
            predicted = time.perf_counter()
            form = method._build_form(t0)
            built = time.perf_counter()
            if prediction is not None and not prediction["converged"]:
                result = dict(prediction, reason="predictor_" + prediction["reason"])
                ok, count = False, 0
            else:
                ok, count = method._newton_solve(form)
                result = method.last_newton_result
            finished = time.perf_counter()
            cpu_used = time.process_time() - cpu_start
            if prediction is not None:
                for record in prediction["history"]:
                    iteration_rows.append(dict(step=n + 1, phase="predictor", **record))
            if prediction is None or prediction["converged"]:
                for record in result["history"]:
                    iteration_rows.append(dict(step=n + 1, phase="main", **record))
            summary["damped_iterations"] += sum(
                h["accepted"] and h["alpha"] < 1 for h in result["history"])
            step_record = dict(
                step=n + 1, start_time=t0, end_time=end_time, dt=dt,
                converged=ok, iterations=count, reason=result["reason"],
                residual_norm=result["residual_norm"], step_norm=result["step_norm"],
                guess_seconds=predicted - start, form_seconds=built - predicted,
                predictor_iterations=prediction["iterations"] if prediction is not None else 0,
                newton_seconds=finished - built, update_seconds=0.0,
                method_wall_seconds=finished - start, method_cpu_seconds=cpu_used,
                diagnostic_seconds=0.0, lambda1=None, lambda2=None,
            )
            summary["method_wall_seconds"] += finished - start
            summary["method_cpu_seconds"] += cpu_used
            if not ok:
                step_rows.append(step_record)
                summary.update(status="failed", failure_step=n + 1, failure_reason=result["reason"])
                break

            start = time.perf_counter()
            if constrained:
                comp = method._get_gfu_components()
                step_record["lambda1"] = float(comp[4 * degree].vec.FV().NumPy()[0])
                step_record["lambda2"] = float(comp[4 * degree + 1].vec.FV().NumPy()[0])
            for fraction in np.linspace(0, 1, args.samples)[1:]:
                fields = interval_fields(method, float(fraction))
                mass, energy = invariants(fields, mesh, initial["V_func"](t0 + fraction * dt), quadrature)
                _, energy_check = invariants(fields, mesh, initial["V_func"](t0 + fraction * dt), check_order)
                location = "node" if fraction == 1 else "internal"
                rows.append(dict(step=n + 1, fraction=fraction, time=t0 + fraction * dt,
                                 location=location, mass=mass, energy=energy,
                                 mass_defect=mass - mass0, energy_defect=energy - energy0,
                                 scaled_mass_defect=(mass - mass0) / max(1, abs(mass0)),
                                 scaled_energy_defect=(energy - energy0) / max(1, abs(energy0)),
                                 energy_higher_order=energy_check,
                                 energy_higher_order_defect=energy_check - energy_check0,
                                 energy_quadrature_gap=energy_check - energy))
                summary["max_energy_quadrature_gap"] = max(
                    summary["max_energy_quadrature_gap"], abs(energy_check - energy))
                if location == "node":
                    summary["max_node_energy_higher_order_defect"] = max(
                        summary["max_node_energy_higher_order_defect"], abs(energy_check - energy_check0))
                for name, defect in (("mass", mass - mass0), ("energy", energy - energy0)):
                    key = "max_" + location + "_" + name + "_defect"
                    summary[key] = max(summary[key], abs(defect))
            step_record["diagnostic_seconds"] = time.perf_counter() - start
            start = time.perf_counter()
            while snapshot_index < len(snapshot_times):
                snapshot_time = snapshot_times[snapshot_index]
                if snapshot_time > end_time + 1e-12 * max(1, args.T):
                    break
                fraction = min(1.0, max(0.0, (snapshot_time - t0) / dt))
                summary["snapshots"].append(save_snapshot(
                    mesh, interval_fields(method, fraction), snapshot_time,
                    args.snapshot_points, directory, snapshot_index))
                snapshot_index += 1
            summary["field_output_wall_seconds"] += time.perf_counter() - start
            start, cpu_start = time.perf_counter(), time.process_time()
            method._extrapolate_to_step_end()
            elapsed, cpu_used = time.perf_counter() - start, time.process_time() - cpu_start
            step_record["update_seconds"] = elapsed
            step_record["method_wall_seconds"] += elapsed
            step_record["method_cpu_seconds"] += cpu_used
            summary["method_wall_seconds"] += elapsed
            summary["method_cpu_seconds"] += cpu_used
            start = time.perf_counter()
            if gauss is not None:
                gauss_rows.append(dict(step=n + 1, time=end_time,
                                       **gauss.evaluate(current_fields(method))))
            step_record["diagnostic_seconds"] += time.perf_counter() - start
            summary["diagnostic_wall_seconds"] += step_record["diagnostic_seconds"]
            summary["completed_steps"] = n + 1
            summary["newton_counts"].append(count)
            step_rows.append(step_record)
            write_json(os.path.join(directory, "summary.json"), summary)
            print("  {} k={} dt={} step={}/{} Newton={}".format(
                "constrained" if constrained else "unconstrained", degree, dt,
                n + 1, method.N_T, count), flush=True)
        else:
            summary["status"] = "completed"
            np.savez(os.path.join(directory, "final_coefficients.npz"),
                     **{name: field.vec.FV().NumPy().copy() for name, field in
                        zip(("psi_re", "psi_im", "A", "E"), current_fields(method))})
    except Exception as error:
        summary.update(status="failed", failure_reason=type(error).__name__ + ": " + str(error))
        print("  FAILED: " + summary["failure_reason"], flush=True)
    finally:
        for table in (rows, gauss_rows, step_rows, iteration_rows):
            if table is not None:
                table.close()
        if summary["completed_steps"] == 0:
            for key in list(summary):
                if key.startswith("max_node_") or key.startswith("max_internal_"):
                    summary[key] = None
        write_json(os.path.join(directory, "summary.json"), summary)
    return summary, method


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--case", choices=("52", "53", "54"), default="52")
    result.add_argument("--study", choices=("compare", "convergence"), default="compare")
    result.add_argument("--mesh", choices=("pilot", "manuscript"), default="pilot")
    result.add_argument("--maxh", type=positive_float)
    result.add_argument("--order", type=positive_int, default=1)
    result.add_argument("--k", type=positive_int, nargs="+")
    result.add_argument("--T", type=positive_float, default=0.002)
    result.add_argument("--dt", type=positive_float, nargs="+", default=[0.001])
    result.add_argument("--tol", type=positive_float, default=1e-10)
    result.add_argument("--maxiter", type=positive_int, default=60)
    result.add_argument("--guess", choices=("constant", "unconstrained"), default="constant",
                        help="Optional unconstrained prediction for constrained runs; its cost is included")
    result.add_argument("--bonus-intorder", type=positive_int,
                        help="Additional spatial quadrature order in the equations (unchanged default if omitted)")
    result.add_argument("--samples", type=positive_int, default=5)
    result.add_argument("--diagnostic-order", type=positive_int)
    result.add_argument("--skip-gauss", action="store_true",
                        help="Omit the separate Gauss diagnostic; equations and invariant checks are unchanged")
    result.add_argument("--repeats", type=positive_int, default=1)
    result.add_argument("--reference-refinement", type=positive_int, default=4)
    result.add_argument("--reference-dt", type=positive_float,
                        help="Fix the numerical reference step; it must be smaller than every tested dt")
    result.add_argument("--reference-check", action="store_true",
                        help="Check a halved reference step; retain an explicit --reference-dt, otherwise use the finer solution")
    result.add_argument("--threads", type=positive_int, default=1)
    result.add_argument("--snapshot-times", type=float, nargs="+",
                        help="Example 5.2 field times; evaluated from the computed time polynomial")
    result.add_argument("--snapshot-points", type=positive_int, default=41)
    result.add_argument("--no-snapshots", action="store_true")
    result.add_argument("--output", help="New directory only; existing paths are never overwritten")
    return result


def main(argv=None, paper_example=None):
    options = parser()
    if paper_example is not None:
        if paper_example not in ("51", "52"):
            raise ValueError("Supported reorganized examples are 51 and 52")
        options.set_defaults(case="52", k=[2, 3], guess="unconstrained", skip_gauss=True,
                             study="convergence" if paper_example == "51" else "compare",
                             T=0.5 if paper_example == "51" else 0.2,
                             dt=[0.1, 0.05, 0.02, 0.01] if paper_example == "51" else [0.02],
                             reference_check=False,
                             repeats=1 if paper_example == "51" else 3)
    args = options.parse_args(argv)
    args.paper_example = paper_example or args.case
    if paper_example and (args.case != "52" or args.study != (
            "convergence" if paper_example == "51" else "compare")):
        options.error("This example has a fixed physical problem and study; use run_revision_tests.py for other cases")
    if paper_example == "52" and args.snapshot_times is None:
        args.snapshot_times = [args.T * fraction / 4 for fraction in range(5)]
    if args.no_snapshots:
        args.snapshot_times = None
    if args.snapshot_times is not None:
        if args.case != "52" or args.study != "compare":
            options.error("Field snapshots currently support the two-dimensional comparison only")
        if args.snapshot_points < 3 or any(
                not math.isfinite(t) or t < 0 or t > args.T for t in args.snapshot_times):
            options.error("Snapshots require at least 3 points per axis and finite times within [0,T]")
    if args.samples < 3:
        options.error("--samples must be at least 3 to include interval-interior points")
    if args.maxh is not None and args.mesh == "manuscript":
        options.error("Use --mesh pilot when overriding --maxh")
    if args.study == "convergence" and (len(set(args.dt)) < 2 or args.reference_refinement < 2):
        options.error("Convergence requires at least two dt values and reference refinement >= 2")
    try:
        for dt in args.dt:
            step_count(args.T, dt)
        if args.study == "convergence":
            reference_dt = args.reference_dt or min(args.dt) / args.reference_refinement
            if reference_dt >= min(args.dt):
                raise ValueError("The numerical reference dt must be smaller than every tested dt")
            step_count(args.T, reference_dt)
            if args.reference_check:
                step_count(args.T, reference_dt / 2)
    except ValueError as error:
        options.error(str(error))
    output = args.output or os.path.join(
        ROOT, "revision_outputs", datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_example" + args.paper_example)
    output = os.path.abspath(output)
    if os.path.exists(output):
        options.error("Output already exists; select a NEW directory: " + output)
    os.makedirs(output)
    ngsolve.SetNumThreads(args.threads)
    start = time.perf_counter()
    mesh, initial, periodic, mesh_info = prepare_case(args)
    mesh_seconds = time.perf_counter() - start
    mesh.ngmesh.Save(os.path.join(output, "mesh.vol"))
    metadata = dict(
        options=vars(args), mesh=mesh_info, mesh_wall_seconds=mesh_seconds,
        python=sys.version, platform=platform.platform(), processor=platform.processor(),
        ngsolve=ngsolve.__version__, numpy=np.__version__,
        thread_environment={key: os.environ.get(key) for key in
                            ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        source_sha256={},
        note="Pilot defaults test program operation, not spatial accuracy or long-time behavior.",
    )
    package = os.path.dirname(ROOT)
    sources = [os.path.join(ROOT, name) for name in os.listdir(ROOT) if name.endswith(".py")]
    for directory, _, names in os.walk(os.path.join(package, "Packages")):
        sources.extend(os.path.join(directory, name) for name in names if name.endswith(".py"))
    for path in sorted(sources):
        with open(path, "rb") as stream:
            name = os.path.relpath(path, package).replace(os.sep, "/")
            metadata["source_sha256"][name] = hashlib.sha256(stream.read()).hexdigest()
    write_json(os.path.join(output, "configuration.json"), metadata)
    degrees = list(dict.fromkeys(args.k or [mesh_info["default_k"]]))
    dts = sorted(set(args.dt), reverse=True)
    results, comparisons, convergence, reference_checks = [], [], [], []
    for degree in degrees:
        reference = None
        reference_gap = None
        if args.study == "convergence":
            reference_dt = args.reference_dt or min(dts) / args.reference_refinement
            record, method = run_one(mesh, initial, periodic, args, degree, reference_dt, True,
                                     os.path.join(output, "k{}_reference".format(degree)))
            record["directory"] = "k{}_reference".format(degree)
            results.append(record)
            write_json(os.path.join(output, "results.json"), results)
            if record["status"] == "completed":
                reference = current_fields(method)
            else:
                continue
            if args.reference_check:
                coarse_reference_dt = reference_dt
                check_dt = reference_dt / 2
                name = "k{}_reference_check".format(degree)
                record, method = run_one(mesh, initial, periodic, args, degree, check_dt, True,
                                         os.path.join(output, name))
                record["directory"] = name
                results.append(record)
                write_json(os.path.join(output, "results.json"), results)
                if record["status"] != "completed":
                    continue
                reference_gap = field_errors(current_fields(method), reference, mesh,
                                             record["diagnostic_integration_order"])
                if args.reference_dt is None:
                    reference = current_fields(method)
                    reference_dt = check_dt
                reference_checks.append(dict(k=degree, coarse_dt=coarse_reference_dt,
                                             fine_dt=check_dt, reference_dt=reference_dt,
                                             **reference_gap))
        for index, dt in enumerate(dts):
            for repeat in range(args.repeats):
                branches = [True] if args.study == "convergence" else [False, True]
                if repeat % 2:
                    branches.reverse()
                pair = {}
                pair_fields = {}
                for constrained in branches:
                    name = "k{}_dt{}_repeat{}_{}".format(
                        degree, index + 1, repeat + 1, "on" if constrained else "off")
                    record, method = run_one(mesh, initial, periodic, args, degree, dt, constrained,
                                             os.path.join(output, name), capture_snapshots=repeat == 0)
                    record["directory"] = name
                    results.append(record)
                    write_json(os.path.join(output, "results.json"), results)
                    pair[constrained] = record
                    if record["status"] == "completed":
                        pair_fields[constrained] = current_fields(method)
                    if reference is not None and record["status"] == "completed":
                        errors = field_errors(current_fields(method), reference, mesh,
                                              record["diagnostic_integration_order"])
                        entry = dict(k=degree, dt=dt, repeat=repeat + 1,
                                     reference_dt=reference_dt,
                                     final_step_dt=record["final_step_dt"],
                                     uniform_time_grid=record["uniform_time_grid"], **errors)
                        for field in ("psi", "A", "E"):
                            gap = reference_gap["error_" + field] if reference_gap is not None else None
                            entry["reference_change_" + field] = gap
                            entry["reference_change_over_error_" + field] = (
                                gap / errors["error_" + field]
                                if gap is not None and errors["error_" + field] > 0 else None)
                        convergence.append(entry)
                if len(pair) == 2:
                    complete = all(r["status"] == "completed" for r in pair.values())
                    comparison = dict(
                        k=degree, dt=dt, repeat=repeat + 1, both_completed=complete,
                        method_wall_ratio_on_over_off=(pair[True]["method_wall_seconds"] /
                            pair[False]["method_wall_seconds"]) if complete else None,
                        method_cpu_ratio_on_over_off=(pair[True]["method_cpu_seconds"] /
                            pair[False]["method_cpu_seconds"]) if complete and pair[False]["method_cpu_seconds"] > 0 else None,
                        note="Initial-guess preparation (including prediction when selected) is included. "
                             "Diagnostics, field output and initial setup are excluded.")
                    if complete:
                        comparison.update(field_errors(pair_fields[True], pair_fields[False], mesh,
                                                       pair[True]["diagnostic_integration_order"]))
                    comparisons.append(comparison)
    write_json(os.path.join(output, "results.json"), results)
    write_json(os.path.join(output, "comparisons.json"), comparisons)
    write_json(os.path.join(output, "reference_checks.json"), reference_checks)
    if convergence:
        table = Rows(os.path.join(output, "convergence.csv"))
        previous = {}
        for record in convergence:
            old = previous.get((record["k"], record["repeat"]))
            for field in ("psi", "A", "E"):
                error = record["error_" + field]
                record["rate_" + field] = (
                    math.log(old["error_" + field] / error) / math.log(old["dt"] / record["dt"])
                    if old is not None and error > 0 and old["error_" + field] > 0 else None)
            table.append(record)
            previous[(record["k"], record["repeat"])] = record
        table.close()
    print("Results: " + output, flush=True)
    return 1 if any(row["status"] != "completed" for row in results) else 0


if __name__ == "__main__":
    sys.exit(main())
