"""Time stepping and history output for the two-dimensional examples."""

import csv
import json
import math
import os
import time
from types import SimpleNamespace

from ngsolve37_compat import bootstrap_ngsolve37

bootstrap_ngsolve37()
import numpy as np
from ms_solver_conservative import MSGaussConservative
from field_diagnostics import current_fields, interval_fields, invariants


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


def initialize_stages(method, t0):
    method._set_initial_guess_constant()
    if not method.enforce_invariants:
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


def run_one(mesh, initial, args, degree, dt, constrained, directory,
            capture_snapshots=True, method_class=MSGaussConservative):
    steps = [dt] * step_count(args.T, dt)
    os.mkdir(directory)
    rows = Rows(os.path.join(directory, "invariants.csv"))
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
        method = method_class(mesh=mesh, order=args.order, k=degree, dt=dt,
                              N_T=summary["requested_steps"], enforce_invariants=constrained,
                              newton_tol=args.tol, newton_maxiter=args.maxiter,
                              bonus_intorder=args.bonus_intorder, **initial)
        summary["form_bonus_integration_order"] = method.bio
        summary["initialization_wall_seconds"] = time.perf_counter() - start
        summary["unknowns"] = method.fes.ndof
        summary["free_unknowns"] = sum(method.fes.FreeDofs())
        quadrature = args.diagnostic_order or (4 * (args.order + 1) + 4)
        summary["diagnostic_integration_order"] = quadrature
        check_order = quadrature + 4
        summary["energy_check_integration_order"] = check_order
        start = time.perf_counter()
        mass0, energy0 = invariants(current_fields(method), mesh, initial["V_func"](0), quadrature)
        _, energy_check0 = invariants(current_fields(method), mesh, initial["V_func"](0), check_order)
        summary.update(initial_mass=mass0, initial_energy=energy0, initial_energy_higher_order=energy_check0)
        summary["max_energy_quadrature_gap"] = abs(energy_check0 - energy0)
        rows.append(dict(step=0, fraction=0.0, time=0.0, location="node", mass=mass0,
                         energy=energy0, mass_defect=0.0, energy_defect=0.0,
                         scaled_mass_defect=0.0, scaled_energy_defect=0.0,
                         energy_higher_order=energy_check0, energy_higher_order_defect=0.0,
                         energy_quadrature_gap=energy_check0 - energy0))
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
            prediction = initialize_stages(method, t0)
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
        for table in (rows, step_rows, iteration_rows):
            table.close()
        if summary["completed_steps"] == 0:
            for key in list(summary):
                if key.startswith("max_node_") or key.startswith("max_internal_"):
                    summary[key] = None
        write_json(os.path.join(directory, "summary.json"), summary)
    return summary, method
