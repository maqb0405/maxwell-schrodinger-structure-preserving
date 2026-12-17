"""Run the revised manuscript examples; archived data are never overwritten."""
import argparse
import importlib
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", choices=("51", "51-reference", "52-fields",
                                           "52-newton", "52-long", "52-interval", "53", "54"))
    parser.add_argument("--mode", choices=("on", "off", "both"), default="on", help="Multiplier mode for 5.3/5.4; 52-long always runs both")
    parser.add_argument("--k", type=int, choices=(2, 3), help="Run only this temporal degree in 5.1")
    parser.add_argument("--output", type=Path, help="New directory instead of the standard runs/ layout")
    parser.add_argument("--steps", type=int, help="Total target steps for 5.3/5.4, including completed steps")
    parser.add_argument("--resume", action="store_true", help="Continue a 5.3/5.4 run in --output")
    args = parser.parse_args()
    is3d = args.example in ("53", "54")
    if args.k is not None and args.example != "51":
        parser.error("--k applies only to 51")
    if (args.steps is not None or args.resume or args.mode != "on") and not is3d:
        parser.error("--steps, --resume and --mode apply to 53/54 only")
    if is3d:
        relative = Path("example" + args.example)
        if args.mode != "both":
            relative /= args.mode
    else:
        relative = Path({"51": "example51", "51-reference": "reference51",
                         "52-fields": "example52/fields", "52-newton": "example52/newton",
                         "52-long": "example52/long_time", "52-interval": "example52/interval"}[args.example])
    destination = ROOT / "runs"
    output = Path(os.path.abspath(str(args.output or destination / relative))).resolve()
    for protected in (ROOT / "data", ROOT / "source", ROOT / "plotting", ROOT / "runners"):
        if output == protected or protected in output.parents:
            parser.error("Archived data and program directories are read-only")
    if is3d and os.name == "nt" and not str(output).isascii():
        parser.error("Use an ASCII --output path for the Netgen 3D mesh reader")
    if is3d and args.mode == "both":
        if not args.resume and any((output / mode).exists() for mode in ("on", "off")):
            parser.error("Existing output is protected; choose another --output or run one mode")
        for mode in ("on", "off"):
            command = [sys.executable, "-B", str(Path(__file__).resolve()), args.example,
                       "--mode", mode, "--output", str(output / mode)]
            if args.steps is not None:
                command += ["--steps", str(args.steps)]
            if args.resume:
                command.append("--resume")
            subprocess.run(command, check=True)
        return 0
    if output.exists() and not args.resume:
        parser.error("Output already exists; use another --output")
    print("Example %s%s; output: %s" % (args.example, " " + args.mode if is3d else "", output),
          flush=True)
    if is3d:
        code = ROOT / "source" / ("example" + args.example) / args.mode / "Numerical_Tests"
        sys.path.insert(0, str(code))
        case = importlib.import_module("run_example" + args.example)
        runtime = importlib.import_module("example" + args.example + "_runtime")
        options = ["--output", str(output)]
        if args.steps is not None:
            options += ["--steps", str(args.steps)]
        if args.resume:
            options.append("--resume")
        return runtime.run(case, options)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    if args.example == "51-reference":
        import shutil
        from runners.reference import compute
        output.mkdir(parents=True, exist_ok=False)
        shutil.copy2(ROOT / "data/example51/reference/spatial.npz", output / "spatial.npz")
        compute(output)
        return 0
    from runners.two_dimensional import run
    return run(args, output)


if __name__ == "__main__":
    sys.exit(main())
