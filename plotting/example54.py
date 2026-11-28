"""Check the completed Example 5.4 pair and redraw the original figure styles.

Reads saved data only. No finite element equations are assembled or advanced.
"""

import csv
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter, FuncFormatter, MaxNLocator
from scipy.ndimage import gaussian_filter, label


ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "figures/example54"
FIGURES = HERE
SOURCES = {
    "with": ROOT / "data/example54/on",
    "without": ROOT / "data/example54/off",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def numbers(rows, key):
    result = np.array([float(row[key]) for row in rows])
    assert np.isfinite(result).all(), key
    return result


def sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def load_plotter(filename):
    path = ROOT / "plotting/styles" / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_run(mode, directory):
    summary = read_json(directory / "summary.json")
    config = read_json(directory / "configuration.json")
    history = read_rows(directory / "mass_energy_history.csv")
    steps = read_rows(directory / "steps.csv")
    multipliers = read_rows(directory / "lambda_history.csv")
    iterations = read_rows(directory / "newton_iterations.csv")
    assert summary["status"] == "completed"
    assert summary["completed_steps"] == summary["requested_steps"] == 15
    assert summary["k"] == summary["order"] == 1
    assert summary["dt"] == 0.1 and summary["final_time"] == 1.5
    assert summary["elements"] == 53613
    assert summary["enforce_invariants"] == (mode == "with")
    assert len(history) == 16 and len(steps) == len(multipliers) == 15
    np.testing.assert_allclose(numbers(history, "t"), np.arange(16) / 10,
                               rtol=0, atol=1e-14)
    np.testing.assert_allclose(numbers(steps, "step"), np.arange(1, 16))
    np.testing.assert_allclose(numbers(steps, "t"), numbers(history, "t")[1:])
    np.testing.assert_allclose(numbers(multipliers, "t"), numbers(steps, "t"))
    assert all(row["converged"].lower() == "true" for row in steps)
    assert np.max(numbers(steps, "residual_norm")) <= 1e-10
    assert np.max(numbers(steps, "correction_norm")) <= 1e-10
    assert np.max(numbers(steps, "max_boundary_dof")) == 0
    for field in ("mass", "energy"):
        values = numbers(history, field)
        np.testing.assert_allclose(numbers(history, field + "_error"),
                                   abs(values - values[0]), rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(numbers(steps, field), values[1:], rtol=0, atol=0)
        np.testing.assert_allclose(summary["initial_" + field], values[0], rtol=0, atol=0)
        np.testing.assert_allclose(summary["max_" + field + "_drift"],
                                   np.max(abs(values - values[0])), rtol=1e-12, atol=1e-15)
    for index in (1, 2):
        values = numbers(multipliers, "lambda_" + str(index))
        np.testing.assert_allclose(numbers(steps, "lambda_" + str(index)), values,
                                   rtol=0, atol=0)
        np.testing.assert_allclose(summary["max_abs_lambda" + str(index)], max(abs(values)))
        if mode == "without":
            assert np.count_nonzero(values) == 0
    for field in ("method", "step"):
        np.testing.assert_allclose(sum(numbers(steps, field + "_seconds")),
                                   summary["completed_" + field + "_seconds"], rtol=1e-12)
    total_iterations = int(sum(numbers(steps, "newton_iterations")))
    assert total_iterations == summary["total_newton_iterations"] == len(iterations)
    np.testing.assert_allclose(numbers(steps, "elapsed_seconds"),
                               np.cumsum(numbers(steps, "step_seconds")), rtol=1e-12)
    assert sha256(directory / "mesh.vol") == config["settings"]["mesh_sha256"]
    diagnostics = dict(summary)
    diagnostics.update(
        iteration_counts=dict(Counter(int(row["newton_iterations"]) for row in steps)),
        mean_step_seconds=float(np.mean(numbers(steps, "step_seconds"))),
        max_residual=float(max(numbers(steps, "residual_norm"))),
        max_correction=float(max(numbers(steps, "correction_norm"))),
        max_relative_mass_drift=summary["max_mass_drift"] / summary["initial_mass"],
        input_sha256={path.name: sha256(path) for path in directory.iterdir()
                      if path.suffix == ".csv" or path.name in
                      ("summary.json", "configuration.json")},
    )
    return diagnostics, config, history


def plot_values(plotter, history):
    times = numbers(history, "t")
    # The original values panel uses sans-serif text; the error panels use serif.
    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"]}):
        fig, axes = plt.subplots(2, 1, figsize=(8.4, 7.0), sharex=True, facecolor="white")
        for ax, field, colour in zip(axes, ("mass", "energy"), ("#1565c0", "#d94801")):
            values = numbers(history, field)
            ax.plot(times, values, color=colour, linewidth=2.0)
            ax.scatter(times, values, color=colour, s=12, zorder=3)
            ax.set_ylabel(field.title(), fontsize=12)
            ax.set_title(field.title() + " Evolution", fontsize=13)
            ax.set_ylim(*plotter.nice_limits(values))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
            plotter.style_axes(ax)
        axes[1].set_xlabel("t", fontsize=12)
        fig.tight_layout()
        fig.savefig(str(FIGURES / "mass_energy_evolution_till15_values.png"), dpi=220,
                    bbox_inches="tight", facecolor="white")
        plt.close(fig)


def plot_multiplier(plotter, times, values, index):
    scale = plotter.choose_scale(values)
    power = int(round(np.log10(scale)))
    with plt.rc_context({"font.family": "serif", "mathtext.fontset": "cm",
                         "axes.unicode_minus": False}):
        fig, ax = plt.subplots(figsize=(6.2, 4.3), dpi=220)
        ax.plot(times, values, color="#1f77b4", linewidth=1.35, marker="o",
                markersize=3.4, markeredgewidth=0)
        ax.axhline(0, color="black", linewidth=0.8, alpha=0.45)
        ax.set_xlim(0, 1.5)
        ax.set_xticks(np.arange(6) * 0.3)
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.set_ylim(*plotter.scaled_limits(values, scale))
        ax.set_xlabel(r"$t$", fontsize=12)
        ax.set_ylabel(r"$\lambda_%d$" % index, fontsize=12)
        ax.set_title(r"$\lambda_%d$" % index, fontsize=13, pad=8)
        ax.grid(True, color="#d0d0d0", linewidth=0.65, alpha=0.55)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: "%g" % (value / scale)))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=7))
        ax.tick_params(labelsize=10)
        ax.text(0, 1.015, "1e%d" % power, transform=ax.transAxes,
                ha="left", va="bottom", fontsize=11)
        fig.tight_layout()
        fig.savefig(str(FIGURES / ("example44_lambda%d_evolution.png" % index)),
                    bbox_inches="tight", facecolor="white")
        plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    runs = {mode: check_run(mode, directory) for mode, directory in SOURCES.items()}
    on, on_config, on_history = runs["with"]
    off, off_config, off_history = runs["without"]
    settings_on = dict(on_config["settings"])
    settings_off = dict(off_config["settings"])
    for settings in (settings_on, settings_off):
        settings.pop("enforce_invariants")
        settings["source_sha256"] = dict(settings["source_sha256"])
        settings["source_sha256"].pop("run_settings.json")
    assert settings_on == settings_off
    for name in ("python", "numpy", "ngsolve", "platform", "processor", "thread_environment"):
        assert on_config["environment"][name] == off_config["environment"][name], name
    assert on_history[0] == off_history[0]
    assert sha256(SOURCES["with"] / "psi_sq_snapshot_t_0p00.csv") == sha256(
        SOURCES["without"] / "psi_sq_snapshot_t_0p00.csv")

    report = {
        "status": "passed",
        "same_settings_except_multipliers": True,
        "same_initial_invariants_and_density_samples": True,
        "same_recorded_environment": True,
        "settings": settings_on,
        "environment": on_config["environment"],
        "with_multipliers": on,
        "without_multipliers": off,
        "step_time_ratio": on["completed_step_seconds"] / off["completed_step_seconds"],
        "time_reduction_percent": 100 * (1 - off["completed_step_seconds"] /
                                           on["completed_step_seconds"]),
        "mass_drift_ratio": off["max_mass_drift"] / on["max_mass_drift"],
    }

    mass_plotter = load_plotter("plot_example54_mass_energy.py")
    lambda_plotter = load_plotter("plot_example54_lambda.py")
    iso_plotter = load_plotter("plot_example54_isosurface.py")
    plot_values(mass_plotter, on_history)
    mass_plotter.plot_errors(str(FIGURES / "mass_energy_error_till15.png"),
                             numbers(on_history, "t"), numbers(on_history, "mass_error"),
                             numbers(on_history, "energy_error"))
    multipliers = read_rows(SOURCES["with"] / "lambda_history.csv")
    for index in (1, 2):
        plot_multiplier(lambda_plotter, numbers(multipliers, "t"),
                        numbers(multipliers, "lambda_%d" % index), index)

    # Use the original colours, camera, isovalue and display filter unchanged.
    iso_plotter.DATA_DIR = str(SOURCES["with"])
    iso_plotter.OUT_PATH = str(FIGURES / "psi_abs_iso_0p10_montage_0_03_07_1.png")
    report["surface_display"] = {"isovalue": iso_plotter.ISO_LEVEL,
                                 "gaussian_sigma_grid_units": iso_plotter.SIGMA,
                                 "snapshots": []}
    for time_label, filename in iso_plotter.SNAPSHOTS:
        path = SOURCES["with"] / filename
        rows = read_rows(path)
        coords = np.array([[float(row[key]) for key in ("x", "y", "z")] for row in rows])
        axes = [np.unique(coords[:, i]) for i in range(3)]
        assert all(len(axis) == 26 for axis in axes)
        expected = np.column_stack([grid.ravel() for grid in np.meshgrid(*axes, indexing="ij")])
        np.testing.assert_allclose(coords, expected, rtol=0, atol=0)
        assert min(numbers(rows, "psi_sq")) >= 0
        _, _, _, amplitude = iso_plotter.load_grid(str(path))
        smooth = gaussian_filter(amplitude, sigma=iso_plotter.SIGMA, mode="nearest")
        _, components = label(smooth >= iso_plotter.ISO_LEVEL)
        report["surface_display"]["snapshots"].append({
            "t": float(time_label), "sample_grid": [26, 26, 26],
            "threshold_components": int(components), "max_amplitude": float(amplitude.max()),
        })
    iso_plotter.main()
    report["plotting_python"] = __import__("sys").version
    report["matplotlib_version"] = matplotlib.__version__
    (HERE / "verified_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for mode in ("with_multipliers", "without_multipliers"):
        entry = report[mode]
        print(mode, {key: entry[key] for key in
                     ("max_mass_drift", "max_energy_drift", "completed_step_seconds",
                      "iteration_counts", "max_residual", "max_correction")})
    print("ratio=%.6f, reduction=%.6f%%, mass drift ratio=%.6e" % (
        report["step_time_ratio"], report["time_reduction_percent"], report["mass_drift_ratio"]))
    print(report["surface_display"])


if __name__ == "__main__":
    main()
