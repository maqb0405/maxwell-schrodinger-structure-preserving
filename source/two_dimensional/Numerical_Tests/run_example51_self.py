"""Reference-free temporal refinement with an atomic field checkpoint per step."""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time
from pathlib import Path

from ngsolve37_compat import bootstrap_ngsolve37

bootstrap_ngsolve37()
import ngsolve as ng
import numpy as np
import run_example52 as physical
from ms_solver_conservative import MSGaussConservative
from revision_diagnostics import current_fields, field_errors, invariants
from run_revision_tests import initialize_stages, positive_float, positive_int, step_count

ROOT = Path(__file__).resolve().parent
FIELD_NAMES = ("psi_re", "psi_im", "A", "E")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def atomic_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(str(temporary), str(path))


def atomic_npz(path, fields, metadata):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    arrays = {name: field.vec.FV().NumPy().copy() for name, field in zip(FIELD_NAMES, fields)}
    if not all(np.isfinite(values).all() for values in arrays.values()):
        raise ValueError("Nonfinite field coefficients; checkpoint not committed")
    with temporary.open("wb") as stream:
        np.savez(stream, metadata=np.array(json.dumps(metadata, allow_nan=False)), **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(str(temporary), str(path))


def initial_data():
    return dict(exact_u_re=physical.psi0_re, exact_u_im=physical.psi0_im,
                exact_a=physical.A0, exact_e=physical.E0, V_func=physical.V0)


def case_name(k, dt):
    return "k{}_dt{:g}".format(k, dt)


def checkpoint_metadata(path):
    with np.load(str(path), allow_pickle=False) as values:
        return json.loads(str(values["metadata"]))


def load_fields(path, target):
    with np.load(str(path), allow_pickle=False) as values:
        for name, field in zip(FIELD_NAMES, target):
            if values[name].shape != field.vec.FV().NumPy().shape or not np.isfinite(values[name]).all():
                raise ValueError("Incompatible or nonfinite checkpoint fields")
            field.vec.FV().NumPy()[:] = values[name]


def prepare(args):
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    source_files = [ROOT / name for name in (
        "run_example51_self.py", "ms_solver_conservative.py", "newton_iteration.py",
        "run_example52.py", "run_revision_tests.py", "revision_diagnostics.py", "ngsolve37_compat.py")]
    source_files.extend(sorted((ROOT.parent / "Packages" / "gauss_quadrature").glob("*.py")))
    settings = dict(N_s=args.Ns, maxh=1.0 / args.Ns, T=args.T, time_steps=args.dt,
                    time_degrees=args.k, spatial_order=1, newton_tolerance=args.tol,
                    newton_limit=args.maxiter, threads=args.threads,
                    initial_guess="unconstrained", constrained=True,
                    source_sha256={str(p.relative_to(ROOT.parent)): digest(p) for p in source_files})
    path = output / "configuration.json"
    resume_from = str(Path(args.resume_from).resolve()) if args.resume_from else None
    ng.SetNumThreads(args.threads)
    if path.exists():
        config = read_json(path)
        if config["settings"] != settings:
            raise ValueError("Settings/source code changed; use a new directory")
        if config.get("save_final_only", False) != args.save_final_only or config.get("resume_from") != resume_from:
            raise ValueError("Output policy or imported checkpoints changed")
        if config["mesh_sha256"] != digest(output / "mesh.vol"):
            raise ValueError("Saved mesh has changed")
        mesh = ng.Mesh(str(output / "mesh.vol"))
    else:
        if resume_from:
            prior = read_json(Path(resume_from) / "configuration.json")
            for key, value in settings.items():
                if key != "source_sha256" and prior["settings"][key] != value:
                    raise ValueError("Imported numerical settings differ: " + key)
            for name, value in settings["source_sha256"].items():
                if Path(name).name != "run_example51_self.py" and prior["settings"]["source_sha256"][name] != value:
                    raise ValueError("Imported core numerical code differs: " + name)
            if digest(Path(resume_from) / "mesh.vol") != prior["mesh_sha256"]:
                raise ValueError("Imported mesh has changed")
            shutil.copy2(str(Path(resume_from) / "mesh.vol"), str(output / "mesh.vol"))
            mesh = ng.Mesh(str(output / "mesh.vol"))
        else:
            mesh = physical.make_mesh(1.0, args.Ns)
            mesh.ngmesh.Save(str(output / "mesh.vol"))
        config = dict(settings=settings, elements=mesh.ne, vertices=mesh.nv,
                      mesh_sha256=digest(output / "mesh.vol"), python=sys.version,
                      ngsolve=ng.__version__, numpy=np.__version__, platform=platform.platform(),
                      reference_solution=None, save_final_only=args.save_final_only, resume_from=resume_from,
                      spatial_spaces="H1(order=1) for the wave function and HCurl(order=1) for the vector fields",
                      checkpoint=("Only final fields and complete diagnostics are saved" if args.save_final_only
                                  else "Each accepted time step stores all time-node fields and diagnostics atomically"))
        atomic_json(path, config)
    return output, mesh, config


def run_case(mesh, args, config, k, dt, directory, limit=None):
    directory = Path(directory)
    directory.mkdir(exist_ok=True)
    nsteps = step_count(args.T, dt)
    method = MSGaussConservative(mesh=mesh, order=1, k=k, dt=dt, N_T=nsteps,
                                 newton_tol=args.tol, newton_maxiter=args.maxiter,
                                 enforce_invariants=True, **initial_data())
    spec = dict(k=k, dt=dt, T=args.T, requested_steps=nsteps,
                mesh_sha256=config["mesh_sha256"], settings=config["settings"])
    checkpoints = sorted(directory.glob("state_*.npz"))
    history = []
    if checkpoints:
        expected_names = (["state_{:06d}.npz".format(nsteps)] if args.save_final_only
                          else ["state_{:06d}.npz".format(n) for n in range(len(checkpoints))])
        if [p.name for p in checkpoints] != expected_names:
            raise ValueError("Checkpoint sequence has a gap")
        saved = checkpoint_metadata(checkpoints[-1])
        if saved["spec"] != spec:
            raise ValueError("Checkpoint parameters differ")
        summary = saved["summary"]
        load_fields(checkpoints[-1], current_fields(method))
        if summary["completed_steps"] != (nsteps if args.save_final_only else len(checkpoints) - 1):
            raise ValueError("Checkpoint step mismatch")
        print("RESUME {} at {}/{}".format(directory.name, summary["completed_steps"], nsteps), flush=True)
    else:
        mass0, energy0 = invariants(current_fields(method), mesh, physical.V0(0), 12)
        summary = dict(status="running", k=k, dt=dt, T=args.T, space_order=1,
                       completed_steps=0, requested_steps=nsteps, final_time=0.0,
                       unknowns=method.fes.ndof, free_unknowns=sum(method.fes.FreeDofs()),
                       initial_mass=mass0, initial_energy=energy0, method_wall_seconds=0.0,
                       method_cpu_seconds=0.0, max_node_mass_defect=0.0,
                       max_node_energy_defect=0.0, max_lambda1=0.0, max_lambda2=0.0)
        if args.resume_from:
            prior_directory = Path(args.resume_from).resolve() / directory.name
            prior_states = sorted(prior_directory.glob("state_*.npz"))
            if prior_states:
                imported = checkpoint_metadata(prior_states[-1])
                for key in ("k", "dt", "T", "requested_steps", "mesh_sha256"):
                    if imported["spec"][key] != spec[key]:
                        raise ValueError("Imported checkpoint differs: " + key)
                summary = imported["summary"]
                load_fields(prior_states[-1], current_fields(method))
                for n in range(1, summary["completed_steps"] + 1):
                    history.append(checkpoint_metadata(prior_directory / "state_{:06d}.npz".format(n))["step"])
                print("IMPORTED {} at {}/{}".format(directory.name, summary["completed_steps"], nsteps), flush=True)
        if not args.save_final_only:
            if summary["completed_steps"]:
                raise ValueError("Import into a new directory currently requires --save-final-only")
            atomic_npz(directory / "state_000000.npz", current_fields(method),
                       dict(spec=spec, summary=summary, step=None))
    atomic_json(directory / "progress.json", summary)
    start_step = summary["completed_steps"]
    if start_step == nsteps:
        if not checkpoints and args.save_final_only:
            atomic_npz(directory / "state_{:06d}.npz".format(nsteps), current_fields(method),
                       dict(spec=spec, summary=summary, step=history[-1], history=history))
        return summary
    try:
        for n in range(start_step, nsteps):
            start, cpu_start = time.perf_counter(), time.process_time()
            prediction = initialize_stages(method, n * dt, "unconstrained")
            if prediction is None or not prediction["converged"]:
                raise RuntimeError("Unconstrained prediction failed at step {}".format(n + 1))
            ok, count = method._newton_solve(method._build_form(n * dt))
            result = method.last_newton_result
            if not ok:
                atomic_json(directory / "failure.json", dict(step=n + 1, result=result, prediction=prediction))
                raise RuntimeError("Constrained Newton iteration failed at step {}".format(n + 1))
            for record in (prediction, result):
                if not (0 <= record["residual_norm"] <= args.tol and 0 <= record["step_norm"] <= args.tol):
                    raise RuntimeError("Stopping tolerance not met")
            components = method._get_gfu_components()
            lambda1 = float(components[4 * k].vec.FV().NumPy()[0])
            lambda2 = float(components[4 * k + 1].vec.FV().NumPy()[0])
            method._extrapolate_to_step_end()
            elapsed, cpu = time.perf_counter() - start, time.process_time() - cpu_start
            mass, energy = invariants(current_fields(method), mesh, physical.V0((n + 1) * dt), 12)
            mass_defect, energy_defect = mass - summary["initial_mass"], energy - summary["initial_energy"]
            step = dict(step=n + 1, time=(n + 1) * dt, converged=True,
                        iterations=count, residual_norm=result["residual_norm"], step_norm=result["step_norm"],
                        lambda1=lambda1, lambda2=lambda2, mass=mass, energy=energy,
                        mass_defect=mass_defect, energy_defect=energy_defect,
                        method_wall_seconds=elapsed, method_cpu_seconds=cpu,
                        prediction=prediction, newton=result)
            summary.update(completed_steps=n + 1, final_time=(n + 1) * dt,
                           status="completed" if n + 1 == nsteps else "running",
                           method_wall_seconds=summary["method_wall_seconds"] + elapsed,
                           method_cpu_seconds=summary["method_cpu_seconds"] + cpu,
                           max_node_mass_defect=max(summary["max_node_mass_defect"], abs(mass_defect)),
                           max_node_energy_defect=max(summary["max_node_energy_defect"], abs(energy_defect)),
                           max_lambda1=max(summary["max_lambda1"], abs(lambda1)),
                           max_lambda2=max(summary["max_lambda2"], abs(lambda2)))
            history.append(step)
            if not args.save_final_only or n + 1 == nsteps:
                metadata = dict(spec=spec, summary=summary, step=step)
                if args.save_final_only:
                    metadata["history"] = history
                atomic_npz(directory / "state_{:06d}.npz".format(n + 1), current_fields(method), metadata)
                atomic_json(directory / "progress.json", summary)
            print("DONE {} step={}/{} t={:.6g} Newton={} elapsed={:.2f}s".format(
                directory.name, n + 1, nsteps, (n + 1) * dt, count, elapsed), flush=True)
            if limit and n + 1 - start_step >= limit:
                break
    except BaseException as error:
        atomic_json(directory / "interruption.json", dict(
            error=type(error).__name__ + ": " + str(error),
            note=("Final-only mode: newly computed intermediate fields were not saved." if args.save_final_only
                  else "Only atomic state_*.npz checkpoints are committed. Resume from the last one.")))
        raise
    return summary


def analyze(output, mesh, args):
    template = MSGaussConservative(mesh=mesh, order=1, k=2, dt=args.dt[-1], N_T=1, **initial_data())
    all_differences, all_orders, completed = [], [], []
    for k in args.k:
        values = {}
        for dt in args.dt:
            directory = output / case_name(k, dt)
            final = directory / "state_{:06d}.npz".format(step_count(args.T, dt))
            if not final.exists():
                continue
            saved = checkpoint_metadata(final)
            if saved["summary"]["status"] != "completed":
                raise ValueError("Invalid final checkpoint")
            rows = []
            for n in range(1, step_count(args.T, dt) + 1):
                step = (saved["history"][n - 1] if "history" in saved else
                        checkpoint_metadata(directory / "state_{:06d}.npz".format(n))["step"])
                if step["step"] != n or not step["converged"] or not math.isclose(step["time"], n * dt):
                    raise ValueError("Missing/invalid time step")
                for phase in ("prediction", "newton"):
                    assert step[phase]["converged"]
                    assert 0 <= step[phase]["residual_norm"] <= args.tol
                    assert 0 <= step[phase]["step_norm"] <= args.tol
                rows.append({key: value for key, value in step.items() if key not in ("prediction", "newton")})
            save_csv(directory / "steps.csv", rows)
            completed.append(dict(directory=directory.name, **saved["summary"]))
            state = tuple(ng.GridFunction(space) for space in (
                template.fes_h1, template.fes_h1, template.fes_hc, template.fes_hc))
            load_fields(final, state)
            values[dt] = state
        differences = {}
        for a, b in zip(args.dt[:-1], args.dt[1:]):
            if a not in values or b not in values:
                continue
            error = field_errors(values[a], values[b], mesh, 16)
            check = field_errors(values[a], values[b], mesh, 12)
            for key in error:
                assert math.isclose(error[key], check[key], rel_tol=1e-8, abs_tol=1e-15)
            row = dict(k=k, coarse_dt=a, fine_dt=b,
                       **{"difference_" + name: error["error_" + name] for name in ("psi", "A", "E")})
            differences[a] = row
            all_differences.append(row)
        for a, b, c in zip(args.dt[:-2], args.dt[1:-1], args.dt[2:]):
            if a not in differences or b not in differences:
                continue
            row = dict(k=k, dt1=a, dt2=b, dt3=c,
                       **{"rate_" + name: math.log(differences[a]["difference_" + name] /
                                                  differences[b]["difference_" + name], 2)
                          for name in ("psi", "A", "E")})
            all_orders.append(row)
            print("SELF ORDER " + json.dumps(row), flush=True)
    atomic_json(output / "results.json", dict(completed_runs=len(completed),
        expected_runs=len(args.k) * len(args.dt), runs=completed,
        differences=all_differences, orders=all_orders, reference_solution=None))
    if all_differences:
        save_csv(output / "differences.csv", all_differences)
    if all_orders:
        save_csv(output / "orders.csv", all_orders)


def save_csv(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(str(temporary), str(path))


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--Ns", type=positive_float, default=24)
    result.add_argument("--T", type=positive_float, default=0.5)
    result.add_argument("--dt", type=positive_float, nargs="+", default=[0.01, 0.005, 0.0025, 0.00125])
    result.add_argument("--k", type=positive_int, nargs="+", default=[2, 3])
    result.add_argument("--tol", type=positive_float, default=1e-10)
    result.add_argument("--maxiter", type=positive_int, default=60)
    result.add_argument("--threads", type=positive_int, default=1)
    result.add_argument("--output", required=True)
    result.add_argument("--analyze-only", action="store_true")
    result.add_argument("--save-final-only", action="store_true",
                        help="Keep intermediate fields in memory and save only each completed case")
    result.add_argument("--resume-from", help="Import compatible prior checkpoints when switching output policy")
    return result


def main():
    options = parser()
    args = options.parse_args()
    args.dt = sorted(set(args.dt), reverse=True)
    args.k = list(dict.fromkeys(args.k))
    if len(args.dt) < 3 or any(not math.isclose(a / b, 2) for a, b in zip(args.dt[:-1], args.dt[1:])):
        options.error("Self-convergence requires at least three successively halved time steps")
    for dt in args.dt:
        step_count(args.T, dt)
    output, mesh, config = prepare(args)
    print("MESH Ns={} elements={} vertices={}".format(args.Ns, mesh.ne, mesh.nv), flush=True)
    if not args.analyze_only:
        for k in args.k:
            for dt in args.dt:
                run_case(mesh, args, config, k, dt, output / case_name(k, dt))
                analyze(output, mesh, args)
    analyze(output, mesh, args)


if __name__ == "__main__":
    main()
