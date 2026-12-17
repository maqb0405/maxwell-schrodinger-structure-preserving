"""Reproduce the manuscript figures and tables from archived data or complete new runs."""
import argparse
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", nargs="?", default="all", choices=("all", "51", "52", "53", "54"))
    parser.add_argument("--from-runs", action="store_true", help="Read new full runs in runs/ instead of data/")
    parser.add_argument("--legacy-python", type=Path,
                        help="Optional Python with Matplotlib 3.5.3 for the original field and invariant panels")
    parser.add_argument("--panels", choices=("all", "fields", "other"), default="all", help=argparse.SUPPRESS)
    args = parser.parse_args()
    data = ROOT / ("runs" if args.from_runs else "data")
    results = (data if args.from_runs else ROOT) / "results"
    output = results / "figures"
    output.mkdir(parents=True, exist_ok=True)

    def render(python, example, panels):
        command = [str(python), "-B", str(ROOT / "plot.py"), example, "--panels", panels]
        if args.from_runs:
            command.append("--from-runs")
        subprocess.run(command, check=True)

    # Keep each example's Matplotlib settings separate.
    if args.example == "all" or args.legacy_python:
        if args.example == "all":
            from tables import generate
            generate(data, results / "tables")
        for example in (("51", "52", "53", "54") if args.example == "all" else (args.example,)):
            if args.legacy_python and example in ("52", "53"):
                render(args.legacy_python, example, "fields")
                render(sys.executable, example, "other")
            else:
                render(sys.executable, example, "all")
        print("Figures: " + str(output))
        return

    folder = data / ("example" + args.example)
    if args.example == "51":
        from runners.convergence import convergence
        from plotting import example51
        tables, _ = convergence(folder)
        example51.main(tables, output)
    elif args.example == "52":
        from plotting import example52, interval
        example52.main(folder, output, args.panels)
        if args.panels != "fields":
            interval.main(folder / "interval", output)
    elif args.example == "53":
        from plotting import example53, mesh_section
        example53.main(folder, output, args.panels)
        if args.panels != "fields":
            mesh_section.main(folder, output)
    else:
        from plotting import example54
        example54.main(folder, output)
    print("Example 5.%s: %s" % (args.example[-1], args.panels), flush=True)


if __name__ == "__main__":
    main()
