"""Run Examples 5.1 and 5.2 on the supplied manuscript meshes."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "source/two_dimensional"
sys.path.insert(0, str(CODE / "Numerical_Tests"))
import run_example51 as sine
import time_steps
from field_io import atomic_json, case_name, checkpoint_metadata, save_csv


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


def prepare_sine(template, output, k):
    from runners.convergence import COUNTS

    config = read_json(template / "configuration.json")
    settings = config["settings"]
    settings.update(k=k, T=1.0, time_steps=[1.0 / n for n in COUNTS],
                    source_sha256=source_hashes())
    config.update(python=sys.version, ngsolve=sine.ng.__version__, numpy=sine.np.__version__,
                  archive="data/example51/" + template.name)
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(str(template / "mesh.vol"), str(output / "mesh.vol"))
    if digest(output / "mesh.vol") != config["mesh_sha256"]:
        raise ValueError("Saved mesh checksum mismatch")
    atomic_json(output / "configuration.json", config)
    return config


def run51(args, output):
    from runners.convergence import convergence, step_records
    from runners.reference import compute
    from runners.spatial import assemble

    degrees = [args.k] if args.k else [2, 3]
    for k in degrees:
        target = output / ("k%d" % k)
        template = ROOT / "data/example51" / target.name
        config = prepare_sine(template, target, k)
        settings = config["settings"]
        options = SimpleNamespace(k=k, output=str(target), T=settings["T"],
                                  tol=settings["newton_tolerance"], maxiter=settings["newton_limit"])
        mesh = load_mesh(target / "mesh.vol")
        print("%d triangles; k=%d, p=1, T=%g, dt=%s; both multipliers ON" % (
            mesh.ne, k, options.T, settings["time_steps"]), flush=True)
        for dt in settings["time_steps"]:
            sine.run_case(mesh, options, config, dt)
            case = target / case_name(k, dt)
            saved = checkpoint_metadata(case / "final_fields.npz")
            save_csv(case / "steps.csv", step_records(saved["history"]))

    reference = output / "reference"
    reference.mkdir()
    assemble(mesh, reference)
    compute(reference)
    tables, change = convergence(output, degrees)
    for k, rows in tables.items():
        save_csv(output / ("table%d.csv" % (k - 1)), rows)
    print("Largest change in rate with the finer reference: %.6g" % change)
    return 0


def run52(args, output):
    import run_example52 as physical
    field_run = args.example == "52-fields"
    newton_study = args.example == "52-newton"
    template = ROOT / "data/example52" / ("fields" if field_run or newton_study else "long_time")
    config = read_json(template / "configuration.json")
    options = physical.run_options(config)
    if options.guess != "unconstrained":
        raise ValueError("Example 5.2 requires the recorded unconstrained prediction.")
    if newton_study:
        options.dt, options.snapshot_times = [0.1], None
    mesh_source = template / "mesh.vol"
    options.output = str(output)
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(str(mesh_source), str(output / "mesh.vol"))
    mesh = load_mesh(output / "mesh.vol")
    config.update(options=vars(options),
                  python=sys.version, ngsolve=sine.ng.__version__, numpy=sine.np.__version__,
                  source_sha256=source_hashes(), mesh_sha256=digest(output / "mesh.vol"))
    if config["mesh"]["elements"] != mesh.ne:
        raise ValueError("Unexpected Example 5.2 mesh")
    if newton_study:
        config.update(dt=0.1, s=[1, 2], k=2, p=1, T=options.T, elements=mesh.ne,
                      initial_data="A(0) = s*A0; psi and E are unchanged.")
    atomic_json(output / "configuration.json", config)
    initial = physical.initial_data()
    if newton_study:
        for scale in (1, 2):
            print("Example 5.2, tau=0.1, s=%d" % scale, flush=True)
            initial["exact_a"] = physical.A0 if scale == 1 else lambda t: 2 * physical.A0(t)
            folder = output / ("dt_0p1_s%d" % scale)
            result, method = time_steps.run_one(mesh, initial, options, 2, 0.1, True,
                                              str(folder), capture_snapshots=False)
            if result["status"] != "completed":
                raise RuntimeError("Incomplete Newton test: " + str(folder))
            del method
        return 0
    records = []
    for on in ([True] if field_run else [False, True]):
        name = "k2_dt1_repeat1_" + ("on" if on else "off")
        print("%d triangles; p=1, k=2, T=%g, dt=%g, multipliers=%s" % (
            mesh.ne, options.T, options.dt[0], on), flush=True)
        record, _ = time_steps.run_one(mesh, initial, options, 2, options.dt[0], on,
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
    if args.example == "51":
        return run51(args, output)
    if args.example == "52-interval":
        from runners import interval
        return interval.run(output)
    return run52(args, output)
