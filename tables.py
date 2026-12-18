"""Derive the four manuscript tables from the final fields and time histories."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, label):
    if not ok:
        raise ValueError(label)


def write(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def newton_counts(directory, n, with_multipliers, two_dimensional):
    steps = rows(directory / "steps.csv")
    require([int(r["step"]) for r in steps] == list(range(1, n+1)), str(directory))
    require(all(r["converged"] == "True" for r in steps), "Unconverged step in " + str(directory))
    counts = []
    for step in steps:
        prediction = int(step.get("predictor_iterations", 0))
        if two_dimensional:
            total = prediction + int(step["iterations"])
        else:
            # The 3D CSV already includes both phases in newton_iterations.
            total = int(step["newton_iterations"])
            if with_multipliers:
                require(total == prediction + int(step["corrector_iterations"]), "3D iteration sum")
        require((prediction > 0) == with_multipliers, "Incorrect predictor mode")
        counts.append(total)
    log = directory / "newton_iterations.csv"
    if log.is_file():
        iterations = rows(log)
        by_step = Counter(int(row["step"]) for row in iterations)
        require(len(iterations) == sum(counts) and
                [by_step[i] for i in range(1, n+1)] == counts, "Iteration log: " + str(directory))
    return steps, counts


def newton_table(data):
    case = data / "example52"
    cfg = read_json(case / "newton/configuration.json")
    require((cfg["s"], cfg["elements"], cfg["dt"]) == ([1, 2], 1346, 0.1), "Table 3 settings")
    limits = {
        "fields": read_json(case / "fields/configuration.json")["options"]["maxiter"],
        "newton": cfg["max_iterations_per_phase"] if "max_iterations_per_phase" in cfg else cfg["options"]["maxiter"],
    }
    table = []
    for dt, scale, path in ((0.025, 1, "fields/k2_dt1_repeat1_on"),
                            (0.1, 1, "newton/dt_0p1_s1"), (0.1, 2, "newton/dt_0p1_s2")):
        directory = case / path
        s = read_json(directory / "summary.json")
        require(s["status"] == "completed" and s["dt"] == dt and s["T"] == 1 and
                s["k"] == 2 and s["space_order"] == 1 and s["constrained"] and
                s["newton_tolerance"] == 1e-10 and s["newton_limit"] == limits[directory.parent.name],
                str(directory))
        _, counts = newton_counts(directory, round(1 / dt), True, True)
        table.append(dict(tau=dt, s=scale, total_iterations=sum(counts),
                          mean_per_step="%.2f" % (sum(counts) / len(counts)),
                          maximum_per_step=max(counts)))
    return table


def comparison(data):
    table = []
    for case, final_time, n in (("52", 100, 1000), ("53", 7, 35), ("54", 1.5, 15)):
        two_d = case == "52"
        for mode in ("off", "on"):
            folder = data / ("example" + case)
            directory = folder / ("long_time/k2_dt1_repeat1_" + mode if two_d else mode)
            summary = read_json(directory / "summary.json")
            require(summary["status"] == "completed" and summary["completed_steps"] == n, str(directory))
            steps, counts = newton_counts(directory, n, mode == "on", two_d)
            if two_d:
                history = [r for r in rows(directory / "invariants.csv") if r["location"] == "node"]
                time_key, seconds, total = "time", "method_wall_seconds", "method_wall_seconds"
                require(summary["constrained"] == (mode == "on"), str(directory))
            else:
                history = rows(directory / "mass_energy_history.csv")
                time_key, seconds, total = "t", "step_seconds", "completed_step_seconds"
                require(sum(counts) == summary["total_newton_iterations"], str(directory))
            require(len(history) == n+1 and all(math.isclose(float(row[time_key]), j*final_time/n,
                    abs_tol=1e-12) for j, row in enumerate(history)), "Time nodes: " + str(directory))
            maxima = []
            for field in ("mass", "energy"):
                initial = float(history[0][field])
                drift = max(abs(float(row[field])-initial) for row in history)
                key = "max_node_" + field + "_defect" if two_d else "max_" + field + "_drift"
                require(math.isclose(drift, summary[key], rel_tol=1e-10), "Drift: " + str(directory))
                maxima.append(drift)
            elapsed = math.fsum(float(row[seconds]) for row in steps)
            require(math.isclose(elapsed, summary[total], rel_tol=1e-10), "Timing: " + str(directory))
            table.append(dict(example="5." + case[1], multipliers="With" if mode == "on" else "Without",
                              max_mass_drift=maxima[0], max_energy_drift=maxima[1],
                              total_newton_iterations=sum(counts), time_s="%.2f" % elapsed))
    return table


def paper_diagnostics(data, rate_change, comparison_rows):
    """Numerical observations in the text, in addition to the four tables."""
    import numpy as np
    from runners.convergence import COUNTS

    counts = {}
    for k in (2, 3):
        totals = []
        for n in COUNTS:
            run = data / ("example51/k%d/k%d_dt%.6g" % (k, k, 1/n))
            steps = rows(run / "steps.csv")
            require(len(steps) == n, str(run))
            for step in steps:
                total = int(step["predictor_iterations"]) + int(step["iterations"])
                require(total == int(step["total_iterations"]), str(run))
                totals.append(total)
        counts["k%d" % k] = [min(totals), max(totals)]

    e52 = data / "example52"
    series = rows(e52 / "interval/mass_energy_0_0p5.csv")
    peaks = {}
    for field in ("mass", "energy"):
        initial = float(series[0][field])
        peak = max(abs(float(r[field]) - initial) for r in series)
        peaks[field] = {"absolute": peak, "percent": 100 * peak / abs(initial)}
    # Final tolerance checks have alpha=0 and are not backtracking steps.
    backtracks = []
    for directory in ("fields/k2_dt1_repeat1_on", "newton/dt_0p1_s1", "newton/dt_0p1_s2"):
        log = rows(e52 / directory / "newton_iterations.csv")
        backtracks.append(sum(r["accepted"] == "True" and float(r["alpha"]) < 1 for r in log))

    e53 = data / "example53/on"
    origin = []
    for t in range(8):
        frame = rows(e53 / ("slice_z0_t_%dp0.csv" % t))
        point, = [r for r in frame if all(float(r[c]) == 0 for c in "xyz")]
        origin.append(complex(float(point["psi_re"]), float(point["psi_im"])))
    phase = np.unwrap(np.angle(origin))
    slope, intercept = np.polyfit(np.arange(len(phase)), phase, 1)
    start = rows(e53 / "mass_energy_history.csv")[0]
    phase_data = dict(time=list(range(len(origin))), psi_real=np.real(origin).tolist(),
                      psi_imag=np.imag(origin).tolist(), phase_rad=phase.tolist(),
                      slope=float(slope), intercept=float(intercept),
                      minus_E0_over_M0=-float(start["energy"]) / float(start["mass"]))

    ratios = {}
    for off, on in zip(comparison_rows[::2], comparison_rows[1::2]):
        ratios[on["example"]] = dict(
            iterations=on["total_newton_iterations"] / off["total_newton_iterations"],
            elapsed_time=float(on["time_s"]) / float(off["time_s"]),
            mass_drift_reduction=off["max_mass_drift"] / on["max_mass_drift"])
    return dict(example51=dict(iterations_per_step_min_max=counts,
                               max_rate_change_N800_to_N1600=rate_change),
                example52=dict(figure5_peak_deviations=peaks, table3_damped_updates=backtracks),
                example53=dict(origin=phase_data), tableA1_ratios=ratios)


def generate(data, output):
    from runners.convergence import convergence
    tables, change = convergence(data / "example51")
    for k, records in tables.items():
        write(output / ("table%d.csv" % (k-1)), records)
    write(output / "table3.csv", newton_table(data))
    compared = comparison(data)
    write(output / "tableA1.csv", compared)
    report = paper_diagnostics(data, change, compared)
    report_path = output.parent / "diagnostics.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="ascii")
    print("Tables 1, 2, 3 and A.1: " + str(output))
    print("Numerical checks: " + str(report_path))
    print("Largest rate change with the 1/1600 reference: %.6g" % change)
    return change


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-runs", action="store_true", help="Use completed runs instead of the supplied data")
    runs = p.parse_args().from_runs
    base = ROOT / "runs" if runs else ROOT
    generate(base if runs else ROOT / "data", base / "results/tables")
