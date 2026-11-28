"""Redraw the manuscript figures from archived data, without NGSolve."""
import argparse
import csv
import importlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", choices=("all", "51", "52", "53", "54"), default="all", nargs="?")
    args = parser.parse_args()
    if args.example == "all":
        # Separate processes prevent one example's Matplotlib style leaking into another.
        for example in ("51", "52", "53", "54"):
            subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), example], check=True)
        return
    for example in (("51", "52", "53", "54") if args.example == "all" else (args.example,)):
        module = importlib.import_module("plotting.example" + example)
        module.main()
        if example == "52":
            from plotting.interval import main as plot_interval
            plot_interval()
        if example == "53":
            from plotting.mesh_section import load_geometry, plot_mesh
            section, edges, info = load_geometry()
            output = ROOT / "figures/example53"
            plot_mesh(section, edges, output)
            (output / "mesh_figure_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        print("Figures written to " + str(ROOT / "figures" / ("example" + example)))


if __name__ == "__main__":
    main()
