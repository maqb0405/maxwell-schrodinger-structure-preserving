"""Small k=2 self-convergence test with Gauss-compatible initial fields.

Only the initial electric field is corrected. Time stepping is unchanged;
the Gauss residual is measured, never projected away during evolution.
"""

import argparse
import contextlib
import json
import math
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import run_sine_initial_self as base
from revision_diagnostics import GaussDiagnostic

ng, np = base.ng, base.np
ROOT = Path(__file__).resolve().parent


def electric_initial(t):
    gx = ng.sin(np.pi * ng.x / 2) ** 2
    gy = ng.sin(np.pi * ng.y / 2) ** 2
    fx = ng.x - 1 - ng.sin(np.pi * ng.x) / np.pi
    fy = ng.y - 1 - ng.sin(np.pi * ng.y) / np.pi
    return -0.25 * ng.CF((fx * gy, gx * fy))


def initial_data():
    data = base.initial_data()
    data["exact_e"] = electric_initial
    return data


def charge_norm(diagnostic, fields):
    u, v = fields[:2]
    load = ng.LinearForm(diagnostic.space)
    load += (u * u + v * v) * diagnostic.q * diagnostic.measure
    load.Assemble()
    residual = load.vec.CreateVector()
    residual.data = diagnostic.project * load.vec
    return diagnostic._norm(residual)


def gauss_record(diagnostic, fields, step, t):
    result = diagnostic.evaluate(fields)
    density_norm = charge_norm(diagnostic, fields)
    return dict(step=step, time=t, charge_dual_h1=density_norm,
                relative_gauss=result["gauss_dual_h1"] / density_norm, **result)


def correct_initial_electric(method):
    """Enforce (E_h,grad q_h)=(|psi_h|^2,q_h) once, at t=0."""
    diagnostic = GaussDiagnostic(method, False, 12)
    fields = base.current_fields(method)
    before = diagnostic.evaluate(fields)["gauss_dual_h1"]
    s, q = method.fes_h1.TnT()
    measure = ng.dx(bonus_intorder=12)
    stiffness = ng.BilinearForm(method.fes_h1, symmetric=True)
    stiffness += ng.InnerProduct(ng.grad(s), ng.grad(q)) * measure
    stiffness.Assemble()
    load = ng.LinearForm(method.fes_h1)
    load += ((method.ure_n ** 2 + method.uim_n ** 2) * q
             - ng.InnerProduct(method.E_n, ng.grad(q))) * measure
    load.Assemble()
    chi = ng.GridFunction(method.fes_h1)
    chi.vec.data = stiffness.mat.Inverse(method.fes_h1.FreeDofs()) * load.vec

    # A mass projection avoids relying on interpolation of a piecewise gradient.
    trial, test = method.fes_hc.TnT()
    mass = ng.BilinearForm(method.fes_hc, symmetric=True)
    mass += ng.InnerProduct(trial, test) * measure
    mass.Assemble()
    gradient_load = ng.LinearForm(method.fes_hc)
    gradient_load += ng.InnerProduct(ng.grad(chi), test) * measure
    gradient_load.Assemble()
    correction = ng.GridFunction(method.fes_hc)
    correction.vec.data = mass.mat.Inverse(method.fes_hc.FreeDofs()) * gradient_load.vec
    difference = correction - ng.grad(chi)
    gradient_error = math.sqrt(max(0.0, ng.Integrate(
        ng.InnerProduct(difference, difference), method.mesh, order=12)))
    method.E_n.vec.data += correction.vec
    after = diagnostic.evaluate(fields)["gauss_dual_h1"]
    boundary_max = max(abs(float(value)) for field, space in zip(
        fields, (method.fes_h1, method.fes_h1, method.fes_hc, method.fes_hc))
        for value, free in zip(field.vec.FV().NumPy(), space.FreeDofs()) if not free)
    if gradient_error > 1e-11 or after > 1e-11 or boundary_max > 1e-13:
        raise RuntimeError("Gauss-compatible initialization failed verification")
    return dict(gauss_before_correction=before, gauss_after_correction=after,
                gradient_representation_error=gradient_error,
                correction_l2=math.sqrt(ng.Integrate(ng.InnerProduct(correction, correction),
                                                    method.mesh, order=12)),
                boundary_dof_max=boundary_max, scalar_free_dofs=sum(method.fes_h1.FreeDofs()))


def prepare(args):
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    paths = [ROOT / name for name in (
        "run_sine_gauss_self.py", "run_sine_initial_self.py", "run_example51_self.py",
        "ms_solver_conservative.py", "newton_iteration.py", "revision_diagnostics.py",
        "run_revision_tests.py", "ngsolve37_compat.py")]
    paths += sorted((ROOT.parent / "Packages" / "gauss_quadrature").glob("*.py"))
    settings = dict(problem="unforced_sine_gauss_compatible", domain_length=2.0,
                    N_s=4, maxh=0.5, expected_elements=34, spatial_order=1, k=2,
                    T=args.T, time_steps=args.dt, newton_tolerance=args.tol,
                    newton_limit=args.maxiter, threads=1, enforce_invariants=True,
                    source_terms=False, exact_solution=None, gauss_correction="initial_only",
                    diagnostic="dual full-H1 norm on H1(order=1), homogeneous Dirichlet",
                    source_sha256={str(p.relative_to(ROOT.parent)): base.digest(p) for p in paths})
    if (output / "configuration.json").exists():
        config = base.read_json(output / "configuration.json")
        if config["settings"] != settings or base.digest(output / "mesh.vol") != config["mesh_sha256"]:
            raise ValueError("Settings/source/mesh changed; choose a new output folder")
        mesh = ng.Mesh(str(output / "mesh.vol"))
    else:
        geo = base.SplineGeometry()
        geo.AddRectangle((0, 0), (2, 2), bcs=("bottom", "right", "top", "left"))
        mesh = ng.Mesh(geo.GenerateMesh(maxh=0.5))
        if mesh.ne != 34:
            raise ValueError("Expected the 34-triangle mesh")
        mesh.ngmesh.Save(str(output / "mesh.vol"))
        manuscript_files = [p for folder in ROOT.parents[1].glob("CPC-manuscript*")
                            for p in folder.glob("CPC-manuscript.*") if p.suffix in (".tex", ".pdf")]
        config = dict(settings=settings, elements=mesh.ne, vertices=mesh.nv,
                      mesh_sha256=base.digest(output / "mesh.vol"), python=base.sys.version,
                      ngsolve=ng.__version__, numpy=np.__version__,
                      manuscript_sha256={str(p): base.digest(p) for p in manuscript_files},
                      note="Initial and final fields saved; no intermediate field checkpoints. "
                           "Gauss history is recorded at every time node. No manuscript edits.")
        base.atomic_json(output / "configuration.json", config)
        for path in paths:
            target = output / "source" / path.relative_to(ROOT.parent)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(path), str(target))
    return output, mesh, config


def run_case(mesh, args, config, dt):
    directory = Path(args.output).resolve() / base.case_name(2, dt)
    directory.mkdir(exist_ok=True)
    spec = dict(settings=config["settings"], mesh_sha256=config["mesh_sha256"], dt=dt)
    final = directory / "final_fields.npz"
    if final.exists():
        saved = base.checkpoint_metadata(final)
        if saved["spec"] != spec or saved["summary"]["status"] != "completed":
            raise ValueError("Incompatible completed result")
        return saved["summary"]
    count = base.step_count(args.T, dt)
    method = base.MSGaussConservative(mesh=mesh, order=1, k=2, dt=dt, N_T=count,
        enforce_invariants=True, newton_tol=args.tol, newton_maxiter=args.maxiter, **initial_data())
    initialization = correct_initial_electric(method)
    fields = base.current_fields(method)
    diagnostic = GaussDiagnostic(method, False, 12)
    gauss_rows = [gauss_record(diagnostic, fields, 0, 0.0)]
    mass0, energy0 = base.invariants(fields, mesh, base.zero(0), 12)
    summary = dict(status="running", k=2, dt=dt, T=args.T, spatial_order=1,
        completed_steps=0, requested_steps=count, final_time=0.0, unknowns=method.fes.ndof,
        free_unknowns=sum(method.fes.FreeDofs()), initial_mass=mass0, initial_energy=energy0,
        initialization=initialization, method_wall_seconds=0.0, max_mass_defect=0.0,
        max_energy_defect=0.0, max_lambda1=0.0, max_lambda2=0.0,
        initial_gauss=gauss_rows[0]["gauss_dual_h1"], max_gauss=gauss_rows[0]["gauss_dual_h1"],
        max_gauss_time=0.0, max_relative_gauss=gauss_rows[0]["relative_gauss"])
    base.atomic_npz(directory / "initial_fields.npz", fields, dict(spec=spec, initialization=initialization))
    print("INITIAL " + json.dumps(initialization), flush=True)
    rows = []
    try:
        for n in range(count):
            start = time.perf_counter()
            prediction = base.initialize_stages(method, n * dt, "unconstrained")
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
            lambda1 = float(components[8].vec.FV().NumPy()[0])
            lambda2 = float(components[9].vec.FV().NumPy()[0])
            method._extrapolate_to_step_end()
            elapsed = time.perf_counter() - start
            mass, energy = base.invariants(fields, mesh, base.zero(0), 12)
            gauss = gauss_record(diagnostic, fields, n + 1, (n + 1) * dt)
            gauss_rows.append(gauss)
            rows.append(dict(step=n + 1, time=(n + 1) * dt, converged=True, iterations=iterations,
                residual_norm=record["residual_norm"], step_norm=record["step_norm"],
                lambda1=lambda1, lambda2=lambda2, mass=mass, energy=energy,
                mass_defect=mass - mass0, energy_defect=energy - energy0,
                method_wall_seconds=elapsed, prediction=prediction, newton=record))
            if gauss["gauss_dual_h1"] > summary["max_gauss"]:
                summary.update(max_gauss=gauss["gauss_dual_h1"], max_gauss_time=gauss["time"])
            summary.update(completed_steps=n + 1, final_time=(n + 1) * dt,
                final_gauss=gauss["gauss_dual_h1"], final_relative_gauss=gauss["relative_gauss"],
                max_relative_gauss=max(summary["max_relative_gauss"], gauss["relative_gauss"]),
                method_wall_seconds=summary["method_wall_seconds"] + elapsed,
                max_mass_defect=max(summary["max_mass_defect"], abs(mass - mass0)),
                max_energy_defect=max(summary["max_energy_defect"], abs(energy - energy0)),
                max_lambda1=max(summary["max_lambda1"], abs(lambda1)),
                max_lambda2=max(summary["max_lambda2"], abs(lambda2)))
            if (n + 1) % 10 == 0 or n + 1 == count:
                print("DONE dt={} step={}/{} Gauss={:.6e} elapsed={:.2f}s".format(
                    dt, n + 1, count, gauss["gauss_dual_h1"], elapsed), flush=True)
        checked = GaussDiagnostic(method, False, 16).evaluate(fields)["gauss_dual_h1"]
        if not math.isclose(checked, summary["final_gauss"], rel_tol=1e-9, abs_tol=1e-13):
            raise RuntimeError("Gauss quadrature check failed")
        summary.update(status="completed", final_gauss_order16=checked)
        base.atomic_npz(final, fields, dict(spec=spec, summary=summary, history=rows, gauss_history=gauss_rows))
        base.atomic_json(directory / "summary.json", summary)
        base.save_csv(directory / "gauss.csv", gauss_rows)
    except BaseException as error:
        base.atomic_json(directory / "failure.json", dict(error=str(error), completed_steps=len(rows)))
        if gauss_rows:
            base.save_csv(directory / "gauss_incomplete.csv", gauss_rows)
        raise
    return summary


def worker(args, config, dt):
    output = Path(args.output).resolve()
    with (output / (base.case_name(2, dt) + ".log")).open("a", encoding="utf-8", buffering=1) as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            ng.SetNumThreads(1)
            return run_case(ng.Mesh(str(output / "mesh.vol")), args, config, dt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--T", type=base.positive_float, default=1.0)
    parser.add_argument("--dt", nargs="+", type=base.positive_float, default=[0.01, 0.005, 0.0025, 0.00125])
    parser.add_argument("--tol", type=base.positive_float, default=1e-10)
    parser.add_argument("--maxiter", type=base.positive_int, default=60)
    parser.add_argument("--jobs", type=base.positive_int, default=4)
    parser.add_argument("--output", required=True)
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    args.k = 2
    args.dt = sorted(set(args.dt), reverse=True)
    if len(args.dt) < 3 or any(not math.isclose(a / b, 2) for a, b in zip(args.dt[:-1], args.dt[1:])):
        parser.error("Use at least three successively halved steps")
    for dt in args.dt:
        base.step_count(args.T, dt)
    ng.SetNumThreads(1)
    output, mesh, config = prepare(args)
    print("MESH {} triangles; k=2; p=1; T={}; dt={}; BOTH MULTIPLIERS ON".format(
        mesh.ne, args.T, args.dt), flush=True)
    if not args.analyze_only:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            pending = [pool.submit(worker, args, config, dt) for dt in args.dt]
            for task in as_completed(pending):
                record = task.result()
                print("COMPLETE " + json.dumps(record), flush=True)
                base.analyze(output, mesh, args)
    base.analyze(output, mesh, args)
    for name, expected in config["manuscript_sha256"].items():
        if base.digest(Path(name)) != expected:
            raise RuntimeError("A manuscript file changed during the test: " + name)
    print("STUDY FINISHED; MANUSCRIPT UNCHANGED", flush=True)


if __name__ == "__main__":
    main()
