"""Output, restart and equal-scope timing for corrected Example 5.4 ON/OFF runs."""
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


def boundary_check(method):
    maxima = {}
    for name, field in zip(FIELD_NAMES, fields(method)):
        values = field.vec.FV().NumPy()
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite field: " + name)
        free = np.array(list(field.space.FreeDofs()), dtype=bool)
        if free.all():
            raise ValueError("No prescribed boundary degrees of freedom: " + name)
        maxima[name] = float(np.max(np.abs(values[~free])))
    if max(maxima.values()) > 1e-12:
        raise ValueError("Homogeneous boundary degrees of freedom are not zero")
    return maxima


def write_tables(directory, state):
    atomic_csv(directory / "mass_energy_history.csv", state["history"],
               ["t", "mass", "energy", "mass_error", "energy_error"])
    atomic_csv(directory / "lambda_history.csv", state["steps"],
               ["t", "lambda_1", "lambda_2", "abs_lambda_1", "abs_lambda_2"])
    atomic_csv(directory / "steps.csv", state["steps"],
               ["step", "t", "converged", "newton_iterations", "residual_norm",
                "step_norm", "correction_norm", "convergence_reason",
                "solve_seconds", "method_seconds", "step_seconds", "elapsed_seconds",
                "lambda_1", "lambda_2", "mass", "energy", "mass_error", "energy_error",
                "max_boundary_dof"])
    rows = [dict(item, step=step["step"], t=step["t"])
            for step in state["steps"] for item in step["newton_history"]]
    atomic_csv(directory / "newton_iterations.csv", rows,
               ["step", "t", "iteration", "residual_norm", "correction_norm",
                "step_norm", "alpha", "accepted"])


def snapshot(case, directory, method, n):
    axis = np.linspace(-case.L, case.L, case.SAMPLE_COUNT)
    coords = [(a, b, c) for a in axis for b in axis for c in axis]
    values = []
    for px, py, pz in coords:
        point = method.mesh(float(px), float(py), float(pz))
        values.append(float(method.ure_n(point)) ** 2 + float(method.uim_n(point)) ** 2)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite density snapshot")
    tag = "{:.2f}".format(n * case.DT).replace(".", "p")
    target = directory / ("psi_sq_snapshot_t_" + tag + ".csv")
    case.save_snapshot_csv(str(target) + ".tmp", coords, values)
    replace_output(str(target) + ".tmp", target)


def measure(case, method, n, initial=None):
    mass, energy = case.compute_mass(method), case.compute_energy(method)
    if not np.isfinite([mass, energy]).all():
        raise ValueError("Nonfinite mass or energy")
    initial = initial or dict(mass=mass, energy=energy)
    return dict(t=n * case.DT, mass=mass, energy=energy,
                mass_error=abs(mass - initial["mass"]), energy_error=abs(energy - initial["energy"]))


def run(case, argv=None):
    parser = argparse.ArgumentParser(description="Corrected Example 5.4, k=1; paired ON/OFF computation")
    parser.add_argument("--steps", type=int, default=int(round(case.T / case.DT)),
                        help="Total target steps, including completed steps (default: 15)")
    parser.add_argument("--output", default=case.OUTPUT_DIR)
    parser.add_argument("--mesh", help="Optional input mesh; its hash must match the supplied mesh")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="Check mesh and spaces; no time integration")
    parser.add_argument("--smoke-test", action="store_true", help="Small mesh only; not paper data")
    args = parser.parse_args(argv)
    if not 1 <= args.steps <= int(round(case.T / case.DT)):
        parser.error("steps must be between 1 and 15")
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
    supplied = root / ("mesh_smoke_test.vol" if smoke else "mesh_example54.vol")
    with (root / "mesh_manifest.json").open(encoding="utf-8") as stream:
        manifest = json.load(stream)[supplied.name]
    if sha256(supplied) != manifest["sha256"]:
        raise ValueError("Supplied mesh does not match its manifest")
    if args.resume:
        mesh_path = directory / "mesh.vol"
        if args.mesh and sha256(args.mesh) != sha256(mesh_path):
            raise ValueError("Resume mesh does not match saved mesh")
    else:
        mesh_path = Path(args.mesh) if args.mesh else supplied
        if sha256(mesh_path) != manifest["sha256"]:
            raise ValueError("Use the shared supplied mesh for the paired comparison")
        shutil.copyfile(str(mesh_path), str(directory / "mesh.vol"))
        mesh_path = directory / "mesh.vol"
    if sha256(mesh_path) != manifest["sha256"]:
        raise ValueError("Saved mesh does not match the shared supplied mesh")
    mesh = ng.Mesh(str(mesh_path))
    if mesh.ne != manifest["elements"]:
        raise ValueError("Mesh element count differs from the manifest")
    enforce = case.ENFORCE_INVARIANTS
    phase = "constrained" if enforce else "unconstrained"
    settings = dict(dt=case.DT, k=case.K, order=case.ORDER, final_time=case.T,
                    half_width=case.L, shift=case.SHIFT, kappa=case.KAPPA,
                    maxh=4.0 if smoke else case.MAXH, sample_count=case.SAMPLE_COUNT,
                    snapshot_steps=sorted(set(case.SNAPSHOT_STEPS) | {int(round(case.T / case.DT))}),
                    elements=mesh.ne, mesh_sha256=sha256(mesh_path), smoke_test=bool(smoke),
                    boundary="homogeneous H1 and tangential HCurl; projected initial boundary dofs",
                    newton_tolerance=1e-10, newton_limit=60, bonus_intorder=2 * case.ORDER + 4,
                    enforce_invariants=enforce, guess="constant", predictor=False,
                    newton_stopping="residual_and_update_as_example52",
                    energy_quadrature_order=2 * case.ORDER + 4,
                    ngsolve_version=ng.__version__, source_sha256={})
    for name in ("run_example54.py", "ms_solver_conservative.py", "newton_iteration.py",
                 "example54_runtime.py", "ngsolve37_compat.py", "run_settings.json", "mesh_manifest.json"):
        settings["source_sha256"][name] = sha256(root / name)
    settings["source_sha256"]["gauss_legendre.py"] = sha256(
        root.parent / "Packages" / "gauss_quadrature" / "gauss_legendre.py")
    if state and state["settings"] != settings:
        raise ValueError("Resume settings, sources, NGSolve version, or mesh have changed")
    if state and state["completed_steps"] > args.steps:
        raise ValueError("Target step precedes the saved state")
    method = case.MSGaussConservative(
        mesh=mesh, order=case.ORDER, k=case.K, dt=case.DT, N_T=args.steps,
        exact_u_re=case.psi0_re, exact_u_im=case.psi0_im, exact_a=case.A0,
        exact_e=case.zero_vec, V_func=case.zero_scalar, f_re_func=None,
        f_im_func=None, g_func=None, enforce_invariants=enforce,
        newton_tol=1e-10, newton_maxiter=60)
    if vectors is not None:
        for name, field in zip(FIELD_NAMES, fields(method)):
            array = field.vec.FV().NumPy()
            if vectors[name].shape != array.shape:
                raise ValueError("Checkpoint coefficient size mismatch")
            array[:] = vectors[name]
    boundary = boundary_check(method)
    atomic_json(directory / "boundary_checks.json", dict(
        boundary_type=settings["boundary"], state_boundary_dofs=boundary,
        h1_dofs=method.fes_h1.ndof, hcurl_dofs=method.fes_hc.ndof,
        h1_fixed=method.fes_h1.ndof - sum(method.fes_h1.FreeDofs()),
        hcurl_fixed=method.fes_hc.ndof - sum(method.fes_hc.FreeDofs())))
    environment = dict(python=sys.version, numpy=np.__version__, ngsolve=ng.__version__,
                       platform=platform.platform(), processor=platform.processor(),
                       pid=os.getpid(), memory=memory_usage(),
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
        state = dict(settings=settings, completed_steps=0, history=[measure(case, method, 0)], steps=[])
        snapshot(case, directory, method, 0)
        save_checkpoint(directory, method, state)
    write_tables(directory, state)
    console = sys.stdout
    status, reason = "running", None
    with open(str(directory / "run.log"), "a", encoding="utf-8") as log, open(
            str(directory / "events.jsonl"), "a", encoding="utf-8") as events:
        sys.stdout = Tee(console, log)

        def record(n, event, **values):
            item = dict(step=n, phase=phase, event=event, wall_timestamp=time.time(),
                        session_seconds=time.perf_counter() - start,
                        memory=memory_usage(), **values)
            events.write(json.dumps(item, allow_nan=False) + "\n")
            events.flush()

        def save_summary():
            summary = dict(status=status, reason=reason, completed_steps=state["completed_steps"],
                           requested_steps=args.steps, final_time=state["completed_steps"] * case.DT,
                           session_wall_seconds=time.perf_counter() - start,
                           completed_method_seconds=sum(row["method_seconds"] for row in state["steps"]),
                           completed_step_seconds=sum(row["step_seconds"] for row in state["steps"]),
                           k=case.K, order=case.ORDER, dt=case.DT, elements=mesh.ne,
                           enforce_invariants=enforce,
                           newton_stopping="residual and update <= 1e-10; same code as corrected Examples 5.2 and 5.3",
                           total_newton_iterations=sum(row["newton_iterations"] for row in state["steps"]),
                           initial_mass=state["history"][0]["mass"],
                           initial_energy=state["history"][0]["energy"],
                           max_mass_drift=max(row["mass_error"] for row in state["history"]),
                           max_energy_drift=max(row["energy_error"] for row in state["history"]),
                           max_abs_lambda1=max([row["abs_lambda_1"] for row in state["steps"]] or [0]),
                           max_abs_lambda2=max([row["abs_lambda_2"] for row in state["steps"]] or [0]),
                           note="Direct {} computation; no prediction. ".format(phase) +
                                "Method time includes equation construction, Newton iteration and field updates. "
                                "Step time additionally includes invariants, boundary checks and scheduled density output. "
                                "Both exclude initialization, checkpoint/CSV/summary writes and final step printing. "
                                "Sums include completed steps across restarts. Session wall time is only this invocation. "
                                "Failed attempts are logged but excluded from completed-step totals. "
                                "OFF multiplier zeros are placeholders: multiplier unknowns and equations are removed.")
            if state["completed_steps"] == 0:
                for key in ("max_mass_drift", "max_energy_drift", "max_abs_lambda1", "max_abs_lambda2"):
                    summary[key] = None
            atomic_json(directory / "summary.json", summary)
            target = directory / "summary.txt"
            with open(str(target) + ".tmp", "w", encoding="utf-8") as stream:
                stream.write("Example 5.4: corrected homogeneous-boundary computation\n")
                for key, value in summary.items():
                    stream.write("{} = {}\n".format(key, value))
            replace_output(str(target) + ".tmp", target)

        try:
            print("Example 5.4: {} elements; k={}, order={}, dt={}, target T={}".format(
                mesh.ne, case.K, case.ORDER, case.DT, args.steps * case.DT), flush=True)
            print("Direct {} computation; residual and update <= 1e-10; no predictor.".format(phase), flush=True)
            print("Smoke test: {}. Resuming at step {}.".format(smoke, state["completed_steps"]), flush=True)
            save_summary()
            for n in range(state["completed_steps"], args.steps):
                started = time.perf_counter()
                method._set_initial_guess_constant()
                form = method._build_form(n * case.DT)
                record(n + 1, "newton_started")
                print("  Step {} {}: newton_started".format(n + 1, phase), flush=True)
                ok, iterations = method._newton_solve(form)
                result = method.last_newton_result
                record(n + 1, "newton_finished", converged=ok, iterations=iterations,
                       residual_norm=result["residual_norm"], step_norm=result["step_norm"],
                       newton_history=result["history"])
                del form
                solved = time.perf_counter()
                if not ok:
                    raise RuntimeError("{} step failed: {}".format(phase, result["reason"]))
                lam1, lam2 = case.get_lagrange_multipliers(method)
                if not np.isfinite([lam1, lam2]).all():
                    raise ValueError("Nonfinite multipliers")
                method._extrapolate_to_step_end()
                method_seconds = time.perf_counter() - started
                boundary = boundary_check(method)
                row = measure(case, method, n + 1, state["history"][0])
                if n + 1 in settings["snapshot_steps"]:
                    snapshot(case, directory, method, n + 1)
                step_seconds = time.perf_counter() - started
                correction = result["history"][-1]["correction_norm"] if result["history"] else 0.0
                step_row = dict(row, step=n + 1, converged=True, newton_iterations=iterations,
                    residual_norm=result["residual_norm"], step_norm=result["step_norm"],
                    correction_norm=correction, convergence_reason=result["reason"],
                    solve_seconds=solved - started, method_seconds=method_seconds,
                    step_seconds=step_seconds,
                    elapsed_seconds=sum(old["step_seconds"] for old in state["steps"]) + step_seconds,
                    lambda_1=lam1, lambda_2=lam2, abs_lambda_1=abs(lam1), abs_lambda_2=abs(lam2),
                    max_boundary_dof=max(boundary.values()), newton_history=result["history"])
                candidate = dict(state, completed_steps=n + 1,
                                 history=state["history"] + [row], steps=state["steps"] + [step_row])
                save_checkpoint(directory, method, candidate)
                state = candidate
                write_tables(directory, state)
                save_summary()
                print("Saved step {}/{}: step_seconds={:.2f}, elapsed_seconds={:.2f}, "
                      "newton_iters={}, |res|={:.3e}, |update|={:.3e}, "
                      "lambda_1={:.6e}, lambda_2={:.6e}, M={:.12e}, E={:.12e}, "
                      "|dM|={:.3e}, |dE|={:.3e}".format(
                    n + 1, args.steps, step_seconds, step_row["elapsed_seconds"], iterations,
                    result["residual_norm"], result["step_norm"], lam1, lam2,
                    row["mass"], row["energy"], row["mass_error"], row["energy_error"]), flush=True)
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
