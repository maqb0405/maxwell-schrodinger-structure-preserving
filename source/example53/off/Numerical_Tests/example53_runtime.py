"""Portable output, restart, and timing support for the unchanged Example 5.3 model."""
import argparse
from contextlib import contextmanager
import csv
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time

import ngsolve as ng
import numpy as np
from example53_checks import traces, verify_periodic

FIELD_NAMES = ("psi_re", "psi_im", "A", "E")


def fields(method):
    return method.ure_n, method.uim_n, method.A_n, method.E_n


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def replace_output(temporary, target):
    # Windows readers may briefly hold a file without delete-sharing permission.
    for attempt in range(8):
        try:
            os.replace(str(temporary), str(target))
            return
        except PermissionError:
            if os.name != "nt" or attempt == 7:
                raise
            time.sleep(0.1 * 2 ** min(attempt, 3))


def atomic_json(path, value):
    temporary = str(path) + ".tmp"
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    replace_output(temporary, path)


def atomic_csv(path, rows, names):
    temporary = str(path) + ".tmp"
    with open(temporary, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=names, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    replace_output(temporary, path)


@contextmanager
def run_lock(directory):
    with open(str(directory / ".run.lock"), "a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError("Another process is using this output directory")
        yield


def memory_usage():
    if os.name == "nt":
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in
                ("peak_working", "working", "peak_paged", "paged", "peak_nonpaged",
                 "nonpaged", "pagefile", "peak_pagefile", "private")]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        if psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return dict(private_bytes=counters.private, working_set_bytes=counters.working,
                        peak_working_set_bytes=counters.peak_working)
        return {}
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return dict(peak_working_set_bytes=int(peak if sys.platform == "darwin" else peak * 1024))
    except (ImportError, AttributeError):
        return {}


class Tee:
    def __init__(self, console, log):
        self.console, self.log = console, log

    def write(self, value):
        self.console.write(value)
        self.log.write(value)
        self.log.flush()

    def flush(self):
        self.console.flush()
        self.log.flush()


def save_checkpoint(directory, method, state):
    temporary = directory / "checkpoint.npz.tmp"
    with open(str(temporary), "wb") as stream:
        np.savez(stream, metadata=np.array(json.dumps(state, allow_nan=False)), **{
            name: field.vec.FV().NumPy() for name, field in zip(FIELD_NAMES, fields(method))})
        stream.flush()
        os.fsync(stream.fileno())
    replace_output(temporary, directory / "checkpoint.npz")


def load_checkpoint(directory):
    with np.load(str(directory / "checkpoint.npz"), allow_pickle=False) as saved:
        state = json.loads(str(saved["metadata"].item()))
        vectors = {name: saved[name].copy() for name in FIELD_NAMES}
    if not all(np.isfinite(vector).all() for vector in vectors.values()):
        raise ValueError("Checkpoint contains nonfinite coefficients")
    n = state["completed_steps"]
    if n < 0 or len(state["history"]) != n + 1 or len(state["steps"]) != n:
        raise ValueError("Checkpoint history is incomplete")
    expected = np.arange(n + 1) * state["settings"]["dt"]
    if not np.allclose([row["t"] for row in state["history"]], expected, rtol=0, atol=1e-12):
        raise ValueError("Checkpoint times are inconsistent")
    return state, vectors


def write_tables(directory, state):
    history, steps = state["history"], state["steps"]
    atomic_csv(directory / "mass_energy_history.csv", history,
               ["t", "mass", "energy", "mass_error", "energy_error",
                "energy_q6", "energy_q6_error", "energy_q12", "energy_q12_error"])
    atomic_csv(directory / "lambda_history.csv", steps,
               ["t", "lambda_1", "lambda_2", "abs_lambda_1", "abs_lambda_2"])
    atomic_csv(directory / "steps.csv", steps,
               ["step", "t", "converged", "newton_iterations",
                "residual_norm", "step_norm", "convergence_reason",
                "constrained_seconds", "method_seconds", "step_seconds", "elapsed_seconds",
                "lambda_1", "lambda_2", "max_periodic_trace_jump"])


def snapshot(case, directory, method, n):
    axis = np.linspace(-case.L, case.L, case.SLICE_COUNT)
    real, imag = case.sample_slice(method.mesh, method, axis, case.Z_SLICE)
    if not np.isfinite(real).all() or not np.isfinite(imag).all():
        raise ValueError("Nonfinite slice values")
    tag = "{:.1f}".format(n * case.DT).replace(".", "p")
    target = directory / ("slice_z0_t_" + tag + ".csv")
    case.save_slice_csv(str(target) + ".tmp", axis, case.Z_SLICE, real, imag)
    replace_output(str(target) + ".tmp", target)


def measure(case, method, n, initial=None):
    mass = case.compute_mass(method)
    energy = case.compute_energy(method)
    legacy = case.compute_energy(method, integration_order=6)
    higher = case.compute_energy(method, integration_order=12)
    if not np.isfinite([mass, energy, legacy, higher]).all():
        raise ValueError("Nonfinite mass or energy")
    if initial is None:
        initial = dict(mass=mass, energy=energy, energy_q6=legacy, energy_q12=higher)
    return dict(t=n * case.DT, mass=mass, energy=energy, energy_q6=legacy, energy_q12=higher,
                mass_error=abs(mass - initial["mass"]), energy_error=abs(energy - initial["energy"]),
                energy_q6_error=abs(legacy - initial["energy_q6"]),
                energy_q12_error=abs(higher - initial["energy_q12"]))


def run(case, argv=None):
    parser = argparse.ArgumentParser(description="Corrected periodic Example 5.3 without multipliers, k=1, same Newton criterion as Example 5.2")
    parser.add_argument("--steps", type=int, default=int(round(case.T / case.DT)))
    parser.add_argument("--output", default=case.OUTPUT_DIR)
    parser.add_argument("--mesh", help="Optional input mesh; production runs require 24433 elements")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="Check mesh and spaces without time integration")
    parser.add_argument("--smoke-test", action="store_true", help="Use the small validation mesh, not paper data")
    args = parser.parse_args(argv)
    if not 1 <= args.steps <= int(round(case.T / case.DT)):
        parser.error("steps must be between 1 and 35")
    directory = Path(args.output).resolve()
    if not args.resume and directory.exists():
        parser.error("Existing output is protected. Use --resume or a new --output directory")
    if args.resume and not (directory / "checkpoint.npz").is_file():
        parser.error("No checkpoint exists in this directory")
    directory.mkdir(parents=True, exist_ok=True)
    try:
        with run_lock(directory):
            return execute(case, args, directory)
    except (Exception, KeyboardInterrupt) as error:
        print("Stopped: {}: {}".format(type(error).__name__, error), file=sys.stderr, flush=True)
        return 1


def execute(case, args, directory):
    start = time.perf_counter()
    root = Path(case.ROOT)
    state, vectors = load_checkpoint(directory) if args.resume else (None, None)
    smoke = state["settings"]["smoke_test"] if state else args.smoke_test
    if args.smoke_test and not smoke:
        raise ValueError("Cannot resume production data in smoke-test mode")
    if smoke and args.steps > 5:
        raise ValueError("Smoke tests are limited to five steps")
    if args.resume:
        mesh_path = directory / "mesh.vol"
        if args.mesh and sha256(args.mesh) != sha256(mesh_path):
            raise ValueError("Resume mesh does not match saved mesh")
    else:
        mesh_path = Path(args.mesh) if args.mesh else root / (
            "mesh_smoke_test.vol" if smoke else "mesh_example53.vol")
        shutil.copyfile(str(mesh_path), str(directory / "mesh.vol"))
        mesh_path = directory / "mesh.vol"
    mesh = ng.Mesh(str(mesh_path))
    expected_elements = 101 if smoke else 24433
    if mesh.ne != expected_elements:
        raise ValueError("Expected {} elements, found {}".format(expected_elements, mesh.ne))
    settings = dict(dt=case.DT, k=case.K, order=case.ORDER, half_width=case.L, epsilon=case.EPS,
                    global_maxh=case.GLOBAL_MAXH, local_levels=case.LOCAL_LEVELS,
                    elements=mesh.ne, mesh_sha256=sha256(mesh_path), smoke_test=bool(smoke),
                    newton_tolerance=1e-10, newton_limit=60, bonus_intorder=2 * case.ORDER + 4,
                    enforce_invariants=False, guess="constant", newton_stopping="residual_and_update_as_example52",
                    energy_quadrature_order=8,
                    energy_check_orders=[6, 12], ngsolve_version=ng.__version__, source_sha256={})
    for name in ("run_example53.py", "ms_solver_conservative_periodic_fixed.py", "newton_iteration.py",
                 "example53_runtime.py", "example53_checks.py", "ngsolve37_compat.py"):
        settings["source_sha256"][name] = sha256(root / name)
    settings["source_sha256"]["gauss_legendre.py"] = sha256(
        root.parent / "Packages" / "gauss_quadrature" / "gauss_legendre.py")
    settings = json.loads(json.dumps(settings))
    if state and state["settings"] != settings:
        raise ValueError("Resume settings, sources, NGSolve version, or mesh have changed")
    if state and state["completed_steps"] > args.steps:
        raise ValueError("Target step precedes the saved state")
    method = case.MSGaussConservativePeriodic(
        mesh=mesh, order=case.ORDER, k=case.K, dt=case.DT, N_T=args.steps,
        exact_u_re=case.psi0_re, exact_u_im=case.psi0_im, exact_a=case.zero_vec,
        exact_e=case.zero_vec, V_func=case.V_func, enforce_invariants=False,
        newton_tol=1e-10, newton_maxiter=60)
    if vectors:
        for name, field in zip(FIELD_NAMES, fields(method)):
            array = field.vec.FV().NumPy()
            if vectors[name].shape != array.shape:
                raise ValueError("Checkpoint coefficient size mismatch")
            array[:] = vectors[name]
    periodic, points = verify_periodic(mesh, method, case.L)
    periodic["state_jumps"] = traces(fields(method), points)
    if max(value for group in periodic["state_jumps"].values() for value in group) > 1e-8:
        raise ValueError("Initial or resumed state fails the periodic trace check")
    atomic_json(directory / "periodic_checks.json", periodic)
    environment = dict(python=sys.version, numpy=np.__version__, ngsolve=ng.__version__,
                       platform=platform.platform(), pid=os.getpid(), memory=memory_usage(),
                       thread_environment={key: os.environ.get(key) for key in
                                           ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")})
    atomic_json(directory / "configuration.json", dict(settings=settings, environment=environment,
                target_steps=args.steps, unknowns=method.fes.ndof, free_unknowns=sum(method.fes.FreeDofs())))
    if args.check_only:
        atomic_json(directory / "preflight_result.json", dict(status="passed", time_steps_run=0,
                    elements=mesh.ne, seconds=time.perf_counter() - start))
        print("Preflight passed: {} elements, {} free unknowns; no time steps run.".format(
            mesh.ne, sum(method.fes.FreeDofs())), flush=True)
        return 0
    if state is None:
        state = dict(settings=settings, completed_steps=0,
                     history=[measure(case, method, 0)], steps=[])
        snapshot(case, directory, method, 0)
        save_checkpoint(directory, method, state)
    write_tables(directory, state)
    console = sys.stdout
    status, reason = "running", None
    with open(str(directory / "run.log"), "a", encoding="utf-8") as log, open(
            str(directory / "events.jsonl"), "a", encoding="utf-8") as events:
        sys.stdout = Tee(console, log)

        def observer(n, phase):
            def record(event, **values):
                item = dict(step=n, phase=phase, event=event, wall_timestamp=time.time(),
                            session_seconds=time.perf_counter() - start, cpu_seconds=time.process_time(),
                            memory=memory_usage(), **values)
                events.write(json.dumps(item, allow_nan=False) + "\n")
                events.flush()
                if event.endswith("started") or event.endswith("finished"):
                    mem = item["memory"].get("private_bytes")
                    detail = "" if mem is None else ", private memory {:.2f} GiB".format(mem / 2**30)
                    print("  Step {} {}: {}{}".format(n, phase, event, detail), flush=True)
            return record

        def save_summary():
            summary = dict(status=status, reason=reason, completed_steps=state["completed_steps"],
                           requested_steps=args.steps, final_time=state["completed_steps"] * case.DT,
                           session_wall_seconds=time.perf_counter() - start,
                           completed_method_seconds=sum(row["method_seconds"] for row in state["steps"]),
                           completed_step_seconds=sum(row["step_seconds"] for row in state["steps"]),
                           k=case.K, order=case.ORDER, dt=case.DT, elements=mesh.ne,
                           enforce_invariants=False,
                           newton_stopping="residual and update <= 1e-10; same Newton code as corrected Example 5.2",
                           total_newton_iterations=sum(row["newton_iterations"] for row in state["steps"]),
                           max_mass_drift=max(row["mass_error"] for row in state["history"]),
                           max_energy_drift=max(row["energy_error"] for row in state["history"]),
                           max_energy_drift_q6=max(row["energy_q6_error"] for row in state["history"]),
                           max_energy_drift_q12=max(row["energy_q12_error"] for row in state["history"]),
                           max_abs_lambda1=max([row["abs_lambda_1"] for row in state["steps"]] or [0]),
                           max_abs_lambda2=max([row["abs_lambda_2"] for row in state["steps"]] or [0]),
                           note="Independent unconstrained computation; no predictor and no multiplier unknowns. "
                                "Newton uses the same residual-and-update criterion as corrected Example 5.2. "
                                "A failed line search does not take an untested full step. "
                                "Step time includes field diagnostics and scheduled sampling, but excludes "
                                "checkpoint/summary writes and final step printing. "
                                "Incomplete attempts are only in events.jsonl. "
                                "Energy uses quadrature order 8, matching the assembled potential term. "
                                "q6 retains the old diagnostic; q12 is a higher-order integration check. "
                                "Quadrature differences do not measure time-stepping error alone.")
            if state["completed_steps"] == 0:
                for key in ("max_mass_drift", "max_energy_drift", "max_energy_drift_q6", "max_energy_drift_q12",
                            "max_abs_lambda1", "max_abs_lambda2"):
                    summary[key] = None
            atomic_json(directory / "summary.json", summary)
            target = directory / "summary.txt"
            with open(str(target) + ".tmp", "w", encoding="utf-8") as stream:
                stream.write("Example 5.3: corrected periodic computation\n")
                for key, value in summary.items():
                    stream.write("{} = {}\n".format(key, value))
            replace_output(str(target) + ".tmp", target)

        try:
            print("Example 5.3: {} elements; k={}, order={}, dt={}, target T={}".format(
                mesh.ne, case.K, case.ORDER, case.DT, args.steps * case.DT), flush=True)
            print("Direct unconstrained computation; residual and update <= 1e-10 (same as Example 5.2); no predictor.",
                  flush=True)
            print("Smoke test: {}. Resuming at step {}.".format(smoke, state["completed_steps"]), flush=True)
            save_summary()
            for n in range(state["completed_steps"], args.steps):
                started = time.perf_counter()
                method._set_initial_guess_constant()
                progress = observer(n + 1, "unconstrained")
                form = method._build_form(n * case.DT)
                progress("newton_started")
                ok, iterations = method._newton_solve(form)
                progress("newton_finished", converged=ok, iterations=iterations,
                         residual_norm=method.last_newton_result["residual_norm"],
                         step_norm=method.last_newton_result["step_norm"])
                del form
                solved = time.perf_counter()
                if not ok:
                    raise RuntimeError("Unconstrained step failed: " + method.last_newton_result["reason"])
                result = method.last_newton_result
                lam1, lam2 = case.get_lagrange_multipliers(method)
                if not np.isfinite([lam1, lam2]).all():
                    raise ValueError("Nonfinite multipliers")
                method._extrapolate_to_step_end()
                method_seconds = time.perf_counter() - started
                jumps = traces(fields(method), points)
                if max(value for group in jumps.values() for value in group) > 1e-8:
                    raise RuntimeError("Computed state fails the periodic trace check")
                row = measure(case, method, n + 1, state["history"][0])
                if (n + 1) % 5 == 0 or n + 1 == args.steps:
                    snapshot(case, directory, method, n + 1)
                step_seconds = time.perf_counter() - started
                step_row = dict(step=n + 1, t=(n + 1) * case.DT, converged=True,
                    newton_iterations=iterations, residual_norm=result["residual_norm"],
                    step_norm=result["step_norm"], convergence_reason=result["reason"],
                    constrained_seconds=solved - started,
                    method_seconds=method_seconds, step_seconds=step_seconds,
                    elapsed_seconds=sum(old["step_seconds"] for old in state["steps"]) + step_seconds,
                    lambda_1=lam1, lambda_2=lam2,
                    abs_lambda_1=abs(lam1), abs_lambda_2=abs(lam2),
                    max_periodic_trace_jump=max(v for group in jumps.values() for v in group))
                candidate = dict(state, completed_steps=n + 1,
                                 history=state["history"] + [row], steps=state["steps"] + [step_row])
                save_checkpoint(directory, method, candidate)
                state = candidate
                write_tables(directory, state)
                save_summary()
                print("Saved step {}/{}: step_seconds={:.2f}, elapsed_seconds={:.2f}, "
                      "newton_iters={}, |res|={:.3e}, lambda_1={:.6e}, lambda_2={:.6e}, "
                      "mass={:.12e}, energy={:.12e}, |dM|={:.3e}, |dE|={:.3e}".format(
                    n + 1, args.steps, step_seconds, step_row["elapsed_seconds"], iterations,
                    result["residual_norm"], lam1, lam2, row["mass"], row["energy"],
                    row["mass_error"], row["energy_error"]), flush=True)
            status = "completed"
        except (Exception, KeyboardInterrupt) as error:
            status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            reason = "{}: {}".format(type(error).__name__, error)
            print(reason, flush=True)
        finally:
            try:
                save_summary()
            finally:
                sys.stdout = console
    print("Status: {}. Results: {}".format(status, directory), flush=True)
    return 0 if status == "completed" else 1
