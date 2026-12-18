"""Verify the archived computations and compare the four tables to the manuscript."""
import argparse
from collections import Counter
import hashlib
import json
import sys

import numpy as np

sys.dont_write_bytecode = True
from tables import ROOT, comparison, newton_table, paper_diagnostics, read_json, require, rows
from runners.convergence import convergence, step_records

DATA = ROOT / "data"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sources():
    for file in DATA.glob("example*/*/configuration.json"):
        case = file.parent.parent.name
        config = read_json(file)
        settings = config.get("settings", config)
        if case in ("example51", "example52"):
            base = ROOT / "source/two_dimensional"
            if file.parent.name == "newton":
                base /= "Numerical_Tests"
        else:
            base = ROOT / "source" / case / file.parent.name / "Numerical_Tests"
            require(sha(base / ("mesh_" + case + ".vol")) == settings["mesh_sha256"], str(base))
        # Historical runs used additional driver scripts. Compare the numerical
        # kernels directly; the release manifest covers all current files.
        kernels = {"newton_iteration.py", "ngsolve37_compat.py", "gauss_legendre.py",
                   "predictor_corrector.py", "example53_checks.py", "run_settings.json",
                   "ms_solver_conservative_periodic_fixed.py" if case == "example53"
                   else "ms_solver_conservative.py"}
        for filename, expected in settings["source_sha256"].items():
            path = base / filename.replace(chr(92), "/")
            if path.name not in kernels:
                continue
            if filename == "gauss_legendre.py":
                path = base.parent / "Packages/gauss_quadrature" / filename
            require(sha(path) == expected, "Recorded source differs: " + str(path))
    fine_mesh = sha(DATA / "example52/fields/mesh.vol")
    require(fine_mesh == read_json(DATA / "example52/newton/configuration.json")["mesh_sha256"]
            == sha(DATA / "example52/interval/constrained_T05/mesh.vol"), "5.2 mesh mismatch")


def verify_newton():
    for path in sorted(DATA.glob("example51/k*/k*_dt*/final_fields.npz")):
        with np.load(path, allow_pickle=False) as fields:
            records = step_records(json.loads(str(fields["metadata"]))["history"])
        require(rows(path.with_name("steps.csv")) == [
            {k: str(v) for k, v in r.items()} for r in records
        ], "5.1 CSV disagrees with the saved step history: " + str(path))
    long_time = DATA / "example52/long_time"
    long_config = read_json(long_time / "configuration.json")
    require(long_config["options"]["tol"] == 1e-12, "5.2 long-time Newton tolerance")
    require(sha(long_time / "mesh.vol") == long_config["mesh_sha256"], "5.2 long-time mesh")
    for path in DATA.glob("example5[234]/**/steps.csv"):
        tol = 1e-10
        if path.parent.parent == long_time:
            tol = long_config["options"]["tol"]
            require(read_json(path.with_name("summary.json"))["newton_tolerance"] == tol, str(path))
        steps = rows(path)
        for row in steps:
            require(row["converged"] == "True", str(path))
            for key in ("residual_norm", "step_norm", "correction_norm",
                        "predictor_residual_norm", "predictor_correction_norm"):
                if key in row:
                    require(0 <= float(row[key]) <= tol, "Newton tolerance: " + str(path))
        log = path.with_name("newton_iterations.csv")
        if log.exists():
            records = rows(log)
            counts = Counter((int(r["step"]), r.get("phase", "main")) for r in records)
            for step in steps:
                n = int(step["step"])
                require(counts[n, "predictor"] == int(step.get("predictor_iterations", 0)), str(path))
            last = {(r["step"], r.get("phase")): r for r in records}
            for r in last.values():
                require(0 <= float(r["residual_norm"]) <= tol and
                        0 <= float(r["correction_norm"]) <= tol, str(log))
    for case, elements, dt in (("53", 24433, 0.2), ("54", 53613, 0.1)):
        for mode in ("on", "off"):
            d = DATA / ("example" + case) / mode
            s = read_json(d / "configuration.json")["settings"]
            require((s["elements"], s["dt"], s["k"], s["order"]) == (elements, dt, 1, 1), str(d))
            require(s["enforce_invariants"] == s.get("predictor", False) == (mode == "on"), str(d))
            require(sha(d / "mesh.vol") == s["mesh_sha256"], str(d))
            for r in rows(d / "steps.csv"):
                if case == "53":
                    require(float(r["max_periodic_trace_jump"]) < 1e-8, "Periodic trace")
                else:
                    require(float(r["max_boundary_dof"]) == 0, "Boundary data")


def verify_diagnostics(report):
    require(report["example51"]["iterations_per_step_min_max"] == {"k2": [4, 5], "k3": [4, 4]},
            "5.1 Newton counts including the predictor")
    require(report["example52"]["table3_damped_updates"] == [0, 0, 0], "Table 3 damping")
    directory = DATA / "example52/interval"
    series = rows(directory / "mass_energy_0_0p5.csv")
    require(len(series) == 4001 and sum(int(r["is_time_node"]) for r in series) == 21, "Figure 5 samples")
    require(len(list((directory / "constrained_T05").glob("interval_*.npz"))) == 20, "Time polynomials")
    for name, target, percent in (("mass", "8.84e-04", "0.044"), ("energy", "6.31e-02", "0.204")):
        peak = report["example52"]["figure5_peak_deviations"][name]
        require("%.2e" % peak["absolute"] == target and "%.3f" % peak["percent"] == percent,
                "Figure 5: " + name)
    phase = report["example53"]["origin"]
    require("%.2f" % phase["slope"] == "0.46" and "%.4f" % phase["minus_E0_over_M0"] == "0.4605",
            "5.3 phase at the origin")
    require(phase["psi_real"][3] > 0 > phase["psi_real"][4], "5.3 sign change")
    for case, ratio in (("5.2", "2.32"), ("5.3", "1.89"), ("5.4", "2.23")):
        require("%.2f" % report["tableA1_ratios"][case]["elapsed_time"] == ratio,
                "Appendix A time ratio: " + case)
    print("Verified iteration counts, within-step deviations, phase and time ratios.")


def compare_cells(key, records, printed):
    require(len(records) == len(printed), key)
    for i, (record, line) in enumerate(zip(records, printed), 1):
        require(len(record) == len(line), key)
        for (field, value), expected in zip(record.items(), line):
            if field.startswith("err_"):
                match = float("%.4e" % float(value)) == float(expected)
            elif field.startswith("rate_") and value != "":
                match = "%.3f" % float(value) == expected
            elif field.startswith("max_"):
                match = float("%.2e" % float(value)) == float(expected)
            else:
                match = str(value) == expected
            require(match, "%s row %d %s: %s != %s" % (key, i, field, value, expected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exact-figures", action="store_true",
                        help="Also require the original PNG bytes, including renderer metadata")
    args = parser.parse_args()
    release = read_json(ROOT / "release.json")
    require((ROOT / "VERSION").read_text().strip() == release["version"], "Version mismatch")
    manifest = read_json(ROOT / "manifest.json")
    for name, expected in manifest.items():
        require(sha(ROOT / name) == expected, "Package file changed: " + name)
    print("Checked %d package files." % len(manifest))
    verify_sources()
    verify_newton()
    tables, delta = convergence(DATA / "example51")
    require(delta < 4e-5, "Reference refinement check")
    calculated = dict(table1=tables[2], table2=tables[3],
                      table3=newton_table(DATA), tableA1=comparison(DATA))
    verify_diagnostics(paper_diagnostics(DATA, delta, calculated["tableA1"]))
    for key, values in calculated.items():
        printed = release["printed_tables"][key]
        compare_cells(key, values, printed)
        path = ROOT / "results/tables" / (key + ".csv")
        if path.exists():
            compare_cells(key, rows(path), printed)
    print("Tables 1, 2, 3 and A.1 agree at the printed precision.")
    if args.exact_figures:
        figures = release["figures_sha256"]
        for name, expected in figures.items():
            require(sha(ROOT / "results/figures" / name) == expected,
                    "PNG differs (check renderer versions and fonts): " + name)
        print("All %d manuscript PNG files are byte-identical." % len(figures))
    print("PASS: v" + release["version"])


if __name__ == "__main__":
    main()
