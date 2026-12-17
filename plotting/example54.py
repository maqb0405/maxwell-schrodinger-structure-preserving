"""Check the completed Example 5.4 run and redraw the original figure styles.

Reads saved data only. No finite element equations are assembled or advanced.
"""

import csv
import hashlib
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter, FuncFormatter, MaxNLocator
from plotting.styles import plot_example54_isosurface as iso
from plotting.styles import plot_example54_lambda as lambdas
from plotting.styles import plot_example54_mass_energy as mass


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
    return history


def plot_values(plotter, history, output):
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
        fig.savefig(str(output / "example54_mass_energy.png"), dpi=220,
                    bbox_inches="tight", facecolor="white")
        plt.close(fig)


def plot_multiplier(plotter, times, values, index, output):
    assert np.all(np.diff(times) > 0) and times[0] > 0
    # Show the zero initial value without changing the recorded interval values.
    times = np.r_[0.0, times]
    values = np.r_[0.0, values]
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
        fig.savefig(str(output / ("example54_lambda%d.png" % index)),
                    bbox_inches="tight", facecolor="white")
        plt.close(fig)


def main(data, output):
    directory = data / "on"
    history = check_run("with", directory)
    plot_values(mass, history, output)
    mass.plot_errors(str(output / "example54_mass_energy_error.png"), numbers(history, "t"),
                     numbers(history, "mass_error"), numbers(history, "energy_error"))
    recorded = read_rows(directory / "lambda_history.csv")
    for index in (1, 2):
        plot_multiplier(lambdas, numbers(recorded, "t"),
                        numbers(recorded, "lambda_%d" % index), index, output)
    for _, filename in iso.SNAPSHOTS:
        snap = read_rows(directory / filename)
        xyz = np.column_stack([numbers(snap, key) for key in ("x", "y", "z")])
        axes = [np.unique(xyz[:, j]) for j in range(3)]
        assert all(len(axis) == 26 for axis in axes)
        np.testing.assert_array_equal(xyz, np.column_stack([x.ravel() for x in np.meshgrid(*axes, indexing="ij")]))
        assert min(numbers(snap, "psi_sq")) >= 0
    iso.plot(directory, output / "example54_isosurface.png")
