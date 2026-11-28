"""Paper settings and saved meshes around the unchanged two-dimensional routines."""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "source/two_dimensional"
sys.path.insert(0, str(CODE / "Numerical_Tests"))
import run_sine_initial_self as sine
import run_revision_tests as original
from run_example51_self import atomic_json, case_name, checkpoint_metadata, load_fields, save_csv
from runners.orders import halving_pairs, halving_triples


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_mesh(path):
    previous = os.getcwd()
    try:
        os.chdir(str(path.parent))
        return sine.ng.Mesh(path.name)
    finally:
        os.chdir(previous)


def source_hashes():
    return {p.relative_to(CODE).as_posix(): digest(p) for p in CODE.rglob("*.py")}


def prepare_sine(template, output, k, smoke):
    config = copy.deepcopy(read_json(template / "configuration.json"))
    settings = config["settings"]
    counts = [100, 200, 400, 800] if template.name == "gauss" else [100, 150, 200, 300, 400, 600, 800]
    final_time = 1.0
    if smoke:
        final_time, counts = 0.02, [2, 4, 8]
    settings.update(k=k, T=final_time, time_steps=[final_time / n for n in counts],
                    source_sha256=source_hashes())
    config.pop("base_directory", None)
    config.pop("manuscript_sha256", None)
    config.update(python=sys.version, ngsolve=sine.ng.__version__, numpy=sine.np.__version__,
                  smoke_test=smoke, archive="data/example51/" + template.name)
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(str(template / "mesh.vol"), str(output / "mesh.vol"))
    if digest(output / "mesh.vol") != config["mesh_sha256"]:
        raise ValueError("Saved mesh checksum mismatch")
    atomic_json(output / "configuration.json", config)
    return config


def analyze51(output):
    config = read_json(output / "configuration.json")
    settings, mesh = config["settings"], load_mesh(output / "mesh.vol")
    levels, k = settings["time_steps"], settings["k"]
    h1 = sine.ng.H1(mesh, order=1, dirichlet=".*")
    hc = sine.ng.HCurl(mesh, order=1, dirichlet=".*")
    values, runs = {}, []
    for dt in levels:
        directory = output / case_name(k, dt)
        final = directory / "final_fields.npz"
        if not final.exists():
            continue
        saved = checkpoint_metadata(final)
        assert saved["spec"]["mesh_sha256"] == config["mesh_sha256"]
        summary = saved["summary"]
        assert summary["status"] == "completed" and summary["final_time"] == settings["T"]
        assert summary["dt"] == dt and summary["k"] == k
        for row in saved["history"]:
            for phase in ("prediction", "newton"):
                assert row[phase]["converged"]
                assert 0 <= row[phase]["residual_norm"] <= settings["newton_tolerance"]
                assert 0 <= row[phase]["step_norm"] <= settings["newton_tolerance"]
        save_csv(directory / "steps.csv", [
            {key: value for key, value in row.items() if key not in ("prediction", "newton")}
            for row in saved["history"]])
        fields = tuple(sine.ng.GridFunction(space) for space in (h1, h1, hc, hc))
        load_fields(final, fields)
        values[dt] = fields
        runs.append(summary)
    differences, orders = [], []
    for a, b in halving_pairs(levels):
        if a not in values or b not in values:
            continue
        errors = sine.field_errors(values[a], values[b], mesh, 16)
        differences.append(dict(k=k, coarse_dt=a, fine_dt=b,
            **{"difference_" + name: errors["error_" + name] for name in ("psi", "A", "E")}))
    by_step = {row["coarse_dt"]: row for row in differences}
    for a, b, c in halving_triples(levels):
        if a not in by_step or b not in by_step:
            continue
        orders.append(dict(k=k, dt1=a, dt2=b, dt3=c, **{
            "rate_" + name: math.log2(by_step[a]["difference_" + name] /
                                      by_step[b]["difference_" + name])
            for name in ("psi", "A", "E")}))
    atomic_json(output / "results.json", dict(completed_runs=len(runs), expected_runs=len(levels),
                runs=runs, differences=differences, orders=orders,
                error_formula="err_w(tau)=||w_tau(T)-w_(tau/2)(T)||_L2",
                order_formula="rate_w(tau)=log2(err_w(tau)/err_w(tau/2))",
                source_terms=False, reference_solution=None, enforce_invariants=True))
    if differences:
        save_csv(output / "differences.csv", differences)
    if orders:
        save_csv(output / "orders.csv", orders)
    print("Self-convergence rates: " + json.dumps(orders), flush=True)


def run51(args, output, gauss=False):
    degrees = [2] if gauss else ([args.k] if args.k else [2, 3])
    for k in degrees:
        target = output if gauss else output / ("k%d" % k)
        if args.analyze_only:
            if not target.exists():
                shutil.copytree(str(ROOT / "data/example51" / ("k%d" % k)), str(target))
            analyze51(target)
            continue
        template = ROOT / "data/example51" / ("gauss" if gauss else "k%d" % k)
        config = prepare_sine(template, target, k, args.smoke_test)
        settings = config["settings"]
        options = SimpleNamespace(k=k, output=str(target), T=settings["T"],
                                  tol=settings["newton_tolerance"], maxiter=settings["newton_limit"])
        mesh = load_mesh(target / "mesh.vol")
        runner = sine
        if gauss:
            import run_sine_gauss_self as runner
        print("%d triangles; k=%d, p=1, T=%g, dt=%s; both multipliers ON" % (
            mesh.ne, k, options.T, settings["time_steps"]), flush=True)
        for dt in settings["time_steps"]:
            runner.run_case(mesh, options, config, dt)
            analyze51(target)
    return 0


def run52(args, output):
    import run_example52 as physical
    field_run = args.example == "52-fields"
    template = ROOT / "data/example52" / ("fields" if field_run else "long_time")
    config = copy.deepcopy(read_json(template / "configuration.json"))
    options = SimpleNamespace(**config["options"])
    if options.guess != "unconstrained":
        raise ValueError("Example 5.2 requires the recorded unconstrained prediction.")
    mesh_source = template / "mesh.vol"
    if args.smoke_test:
        options.T = 2 * options.dt[0]
        options.snapshot_times = [0.0, options.T] if field_run else None
        options.snapshot_points = 9
        mesh_source = ROOT / "data/example52/long_time/mesh.vol"
    options.output = str(output)
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(str(mesh_source), str(output / "mesh.vol"))
    mesh = load_mesh(output / "mesh.vol")
    config.update(options=vars(options), smoke_test=args.smoke_test,
                  python=sys.version, ngsolve=sine.ng.__version__, numpy=sine.np.__version__,
                  source_sha256=source_hashes(), mesh_sha256=digest(output / "mesh.vol"))
    config["mesh"]["elements"] = mesh.ne
    atomic_json(output / "configuration.json", config)
    initial = dict(exact_u_re=physical.psi0_re, exact_u_im=physical.psi0_im,
                   exact_a=physical.A0, exact_e=physical.E0, V_func=physical.V0)
    records = []
    for on in ([True] if field_run else [False, True]):
        name = "k2_dt1_repeat1_" + ("on" if on else "off")
        print("%d triangles; p=1, k=2, T=%g, dt=%g, multipliers=%s" % (
            mesh.ne, options.T, options.dt[0], on), flush=True)
        record, _ = original.run_one(mesh, initial, False, options, 2, options.dt[0], on,
                                     str(output / name))
        record["directory"] = name
        records.append(record)
        atomic_json(output / "results.json", records)
        if record["status"] != "completed":
            raise RuntimeError("Calculation failed; see " + str(output / name / "summary.json"))
    if not field_run:
        off, on = records
        atomic_json(output / "comparisons.json", [dict(
            method_wall_ratio_on_over_off=on["method_wall_seconds"] / off["method_wall_seconds"],
            note="Independent runs; method timing includes prediction but excludes diagnostics and output.")])
    return 0


def run(args, output):
    sine.ng.SetNumThreads(1)
    if args.example in ("51", "51-gauss"):
        return run51(args, output, gauss=args.example == "51-gauss")
    if args.example == "52-interval":
        from runners import interval
        return interval.run(output, smoke=args.smoke_test)
    return run52(args, output)
