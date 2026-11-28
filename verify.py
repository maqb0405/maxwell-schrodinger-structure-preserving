"""Verify release hashes and the archived numerical summaries (standard library only)."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b, label):
    require(math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-25), label)


def check_three_dimensional(example, count, final_time, elements):
    pair = {}
    for mode in ("on", "off"):
        directory = ROOT / "data" / ("example" + example) / mode
        config, summary = read_json(directory / "configuration.json"), read_json(directory / "summary.json")
        settings = config["settings"]
        require(summary["status"] == "completed" and summary["completed_steps"] == count, "Incomplete 3D run")
        require(summary["final_time"] == final_time and settings["elements"] == elements, "3D parameters")
        require(settings["k"] == settings["order"] == 1, "3D degrees")
        require(settings["enforce_invariants"] == (mode == "on"), "Multiplier mode")
        require(sha256(directory / "mesh.vol") == settings["mesh_sha256"], "Mesh hash")
        code = ROOT / "source" / ("example" + example) / mode / "Numerical_Tests"
        for name, expected in settings["source_sha256"].items():
            path = code / name
            if name == "gauss_legendre.py":
                path = code.parent / "Packages/gauss_quadrature" / name
            require(sha256(path) == expected, "Recorded numerical source: " + str(path))
        history, steps = rows(directory / "mass_energy_history.csv"), rows(directory / "steps.csv")
        require(len(history) == count + 1 and len(steps) == count, "History length")
        require(all(row["converged"].lower() == "true" for row in steps), "Newton failure")
        correction = "step_norm" if example == "53" else "correction_norm"
        require(all(0 <= float(row["residual_norm"]) <= 1e-10 and
                    0 <= float(row[correction]) <= 1e-10 for row in steps), "Newton tolerance")
        for index, row in enumerate(history):
            close(row["t"], index * settings["dt"], "Time nodes")
        for name in ("mass", "energy"):
            deviations = [abs(float(row[name]) - float(history[0][name])) for row in history]
            close(max(deviations), summary["max_" + name + "_drift"], name + " drift")
            for row, value in zip(history, deviations):
                close(row[name + "_error"], value, name + " history")
        close(sum(float(row["step_seconds"]) for row in steps), summary["completed_step_seconds"], "Step time")
        require(sum(int(row["newton_iterations"]) for row in steps) == summary["total_newton_iterations"], "Iteration count")
        pair[mode] = summary
        print("5.%s %s: %d steps; max |dM|=%.6e, |dE|=%.6e; %.2f s" % (
            example[-1], mode, count, summary["max_mass_drift"], summary["max_energy_drift"],
            summary["completed_step_seconds"]))
    print("  on/off step-time ratio: %.6f" % (pair["on"]["completed_step_seconds"] / pair["off"]["completed_step_seconds"]))


def check_data():
    for k in (2, 3):
        directory = ROOT / "data/example51" / ("k%d" % k)
        config, result = read_json(directory / "configuration.json"), read_json(directory / "results.json")
        require(config["settings"]["time_steps"] == [1 / n for n in (100, 150, 200, 300, 400, 600, 800)], "5.1 time steps")
        require(config["elements"] == 138 and config["settings"]["spatial_order"] == 1, "5.1 mesh/degree")
        require(config["settings"]["initial_guess"] == "unconstrained_prediction_then_constrained_solve", "5.1 prediction")
        require(config["settings"]["source_terms"] is False and config["settings"]["enforce_invariants"], "5.1 equations")
        require(result["completed_runs"] == 7 and len(result["orders"]) == 3, "5.1 completeness")
        require([round(1 / row["dt1"]) for row in result["orders"]] == [100, 150, 200], "5.1 table rows")
        for name, expected in config["settings"]["source_sha256"].items():
            require(sha256(ROOT / "source/two_dimensional" / name.replace("\\", "/")) == expected, "5.1 numerical source")
        for count in (100, 150, 200, 300, 400, 600, 800):
            run = directory / ("k%d_dt%.6g" % (k, 1 / count))
            require((run / "final_fields.npz").is_file(), "5.1 saved field missing")
            summary = read_json(run / "summary.json")
            require(summary["completed_steps"] == count and summary["status"] == "completed", "5.1 incomplete resolution")
        differences = {row["coarse_dt"]: row for row in result["differences"]}
        require(len(differences) == 5, "5.1 halving differences")
        for row in differences.values():
            close(row["coarse_dt"], 2 * row["fine_dt"], "5.1 halving pair")
        for row in result["orders"]:
            a, b, c = row["dt1"], row["dt2"], row["dt3"]
            close(a, 2 * b, "5.1 first halving")
            close(b, 2 * c, "5.1 second halving")
            for field in ("psi", "A", "E"):
                rate = row["rate_" + field]
                close(math.log2(differences[a]["difference_" + field] / differences[b]["difference_" + field]),
                      rate, "Self-convergence equation")
        print("5.1 k=%d: finest rates %s" % (k, [result["orders"][-1]["rate_" + f] for f in ("psi", "A", "E")]))
    for part, count in (("fields", 40), ("long_time", 1000)):
        directory = ROOT / "data/example52" / part
        options = read_json(directory / "configuration.json")["options"]
        require(options["guess"] == "unconstrained", "5.2 prediction")
        require(options["maxiter"] == (100 if part == "fields" else 60), "5.2 iteration limit")
        for record in read_json(directory / "results.json"):
            require(record["status"] == "completed" and record["completed_steps"] == count, "5.2 completeness")
            history = [r for r in rows(directory / record["directory"] / "invariants.csv") if r["location"] == "node"]
            require(len(history) == count + 1, "5.2 time nodes")
            steps = rows(directory / record["directory"] / "steps.csv")
            require(len(steps) == count and all(row["converged"] == "True" for row in steps), "5.2 Newton steps")
            require(all(0 <= float(row["residual_norm"]) <= 1e-10 and
                        0 <= float(row["step_norm"]) <= 1e-10 for row in steps), "5.2 stopping tests")
            predictions = sum(int(row["predictor_iterations"]) for row in steps)
            require(predictions > 0 if record["constrained"] else predictions == 0, "5.2 predictor use")
            close(sum(float(row["method_wall_seconds"]) for row in steps), record["method_wall_seconds"], "5.2 method time")
            for name in ("mass", "energy"):
                value = max(abs(float(r[name]) - float(history[0][name])) for r in history)
                close(value, record["max_node_" + name + "_defect"], "5.2 " + name)
            print("5.2 %s %s: %d steps; %.2f s" % (part, "on" if record["constrained"] else "off", count, record["method_wall_seconds"]))
    directory = ROOT / "data/example52/interval"
    interval = rows(directory / "mass_energy_0_0p5.csv")
    report = read_json(directory / "verification.json")
    require(len(interval) == report["points"] == 4001, "Interior-time curve data")
    require(report["parameters"]["Ns"] == 24 and report["parameters"]["dt"] == 0.025, "Interior mesh/step")
    require(report["parameters"]["initial_guess"] == "unconstrained", "Interior prediction")
    close(interval[0]["time"], 0, "Interior left node")
    close(interval[-1]["time"], 0.5, "Interior right node")
    require(sum(int(row["is_time_node"]) for row in interval) == 21, "Interior curve time nodes")
    for step in range(1, 21):
        require((directory / "constrained_T05" / ("interval_%04d.npz" % step)).is_file(), "Saved polynomial missing")
    for field in ("mass", "energy"):
        for row in interval:
            close(float(row[field]) - report["initial_" + field], row[field + "_defect"], "Interior defect")
        maximum = max(abs(float(row[field + "_defect"])) for row in interval if not int(row["is_time_node"]))
        close(maximum, report[field]["max_interior_defect"], "Interior maximum drift")
    print("5.2 interior curve: Ns=24, tau=0.025, [0, 0.5], 20 complete polynomials and 4001 values")
    check_three_dimensional("53", 35, 7, 24433)
    check_three_dimensional("54", 15, 1.5, 53613)


def comparison_rows():
    result = []
    directory = ROOT / "data/example52/long_time"
    for summary in read_json(directory / "results.json"):
        steps = rows(directory / summary["directory"] / "steps.csv")
        prediction = sum(int(row["predictor_iterations"]) for row in steps)
        iteration = sum(int(row["iterations"]) for row in steps)
        result.append(dict(example="5.2", multipliers="on" if summary["constrained"] else "off",
            T=100, max_mass_drift=summary["max_node_mass_defect"], max_energy_drift=summary["max_node_energy_defect"],
            predictor_iterations=prediction, main_iterations=iteration, total_newton_iterations=prediction + iteration,
            elapsed_seconds=summary["method_wall_seconds"], timing="method including prediction; excludes diagnostics and output"))
    for example in ("53", "54"):
        for mode in ("off", "on"):
            summary = read_json(ROOT / "data" / ("example" + example) / mode / "summary.json")
            iterations = summary["total_newton_iterations"]
            result.append(dict(example="5." + example[-1], multipliers=mode,
                T=summary["final_time"], max_mass_drift=summary["max_mass_drift"], max_energy_drift=summary["max_energy_drift"],
                predictor_iterations=0, main_iterations=iterations, total_newton_iterations=iterations,
                elapsed_seconds=summary["completed_step_seconds"], timing="step including diagnostics and field sampling"))
    return result


def export_tables():
    """Generate derived CSV tables; original field and history files stay unchanged."""
    def write(path, records):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    for k in (2, 3):
        directory = ROOT / "data/example51" / ("k%d" % k)
        result = read_json(directory / "results.json")
        write(directory / "differences.csv", result["differences"])
        write(directory / "orders.csv", result["orders"])
        errors = {row["coarse_dt"]: row for row in result["differences"]}
        table = []
        for row in result["orders"]:
            record = dict(tau="1/%d" % round(1 / row["dt1"]))
            for field in ("psi", "A", "E"):
                record["err_" + field] = errors[row["dt1"]]["difference_" + field]
                record["rate_" + field] = row["rate_" + field]
            table.append(record)
        write(ROOT / "data/tables" / ("example51_k%d.csv" % k), table)
    write(ROOT / "data/tables/multiplier_comparison.csv", comparison_rows())


def main():
    manifest = read_json(ROOT / "manifest.json")
    for record in manifest["files"]:
        path = ROOT / record["path"]
        require(path.is_file(), "Missing release file: " + record["path"])
        require(path.stat().st_size == record["bytes"] and sha256(path) == record["sha256"],
                "Modified release file: " + record["path"])
    copies = read_json(ROOT / "copy_provenance.json")["copies"]
    for record in copies:
        if record["path"].startswith(("data/", "source/")):
            require(sha256(ROOT / record["path"]) == record["sha256"], "Original source/data copy changed")
    check_data()
    actual = comparison_rows()
    saved = rows(ROOT / "data/tables/multiplier_comparison.csv")
    require(len(saved) == len(actual) == 6, "Comparison table length")
    for a, b in zip(actual, saved):
        for key, value in a.items():
            if isinstance(value, (int, float)):
                close(value, b[key], "Comparison table: " + key)
            else:
                require(value == b[key], "Comparison table label")
    print("PASS: %d release files verified; archived data and numerical sources unchanged." % len(manifest["files"]))


if __name__ == "__main__":
    main()
