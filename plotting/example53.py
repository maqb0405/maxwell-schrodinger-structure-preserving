"""Plot the corrected Example 5.3 data in the original manuscript style."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator, FormatStrFormatter, FuncFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "source/example53/on/Numerical_Tests"
COLORS = ("#1f77b4", "#d62728")
LOG_FLOOR = 1.0e-18


def read_csv(source, name):
    with (source / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(source, name):
    with (source / name).open(encoding="utf-8") as stream:
        return json.load(stream)


def save(fig, output, name, dpi=180):
    fig.canvas.draw()
    fig.savefig(output / (name + ".png"), dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_multipliers(multipliers, steps, summary, output):
    plt.rcdefaults()
    plt.rcParams.update({"pdf.fonttype": 42,
                         "font.family": "Times New Roman", "mathtext.fontset": "stix",
                         "axes.unicode_minus": False, "font.size": 14})
    interval_times = np.array([float(row["t"]) for row in multipliers])
    assert np.all(np.diff(interval_times) > 0) and interval_times[0] > 0
    # Show the zero initial value without changing the recorded interval values.
    plot_times = np.r_[0.0, interval_times]
    for index in (1, 2):
        key = "lambda_%d" % index
        recorded = np.array([float(row[key]) for row in multipliers])
        assert np.isfinite(recorded).all()
        np.testing.assert_allclose(recorded, [float(row[key]) for row in steps], rtol=0, atol=0)
        np.testing.assert_allclose(np.abs(recorded).max(), summary["max_abs_lambda%d" % index], rtol=1e-12)
        series = np.r_[0.0, recorded]
        fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=220)
        line, = ax.plot(plot_times, series, color=COLORS[0], marker="o", markersize=4.0, linewidth=1.8)
        np.testing.assert_array_equal(line.get_xdata()[1:], interval_times)
        np.testing.assert_array_equal(line.get_ydata()[1:], recorded)
        label = r"$\lambda_%d$" % index
        ax.set_title(label, fontsize=18, pad=10)
        ax.set_xlabel(r"$t$", fontsize=18)
        ax.set_ylabel(label, fontsize=18)
        ax.set_xlim(0, 7)
        scale = 1.0e-6
        if index == 1:
            ax.set_ylim(-6 * scale, 6 * scale)
            ax.set_yticks(np.array([-6, -3, 0, 3, 6]) * scale)
            assert np.max(np.abs(series)) < 6 * scale
        else:
            low, high = float(series.min()), float(series.max())
            padding = 0.12 * (high - low) if high > low else max(scale, abs(low) * 0.25)
            ax.set_ylim(low - padding, high + padding)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: "%g" % (y / scale)))
        ax.axhline(0, color="0.45", linewidth=0.9)
        ax.grid(True, color="#d0d0d0", linewidth=0.65, alpha=0.75)
        ax.text(0, 1.02, "1e-6", transform=ax.transAxes, ha="left", va="bottom", fontsize=15)
        fig.tight_layout()
        save(fig, output, "example53_lambda%d" % index, dpi=220)


def wavefunction(snapshots, component, output):
    bound = max(float(np.max(np.abs(frame[component]))) for frame in snapshots)
    norm = Normalize(-bound, bound)
    fig = plt.figure(figsize=(17, 8), dpi=180)
    for index, frame in enumerate(snapshots, 1):
        ax = fig.add_subplot(2, 4, index, projection="3d")
        ax.plot_surface(frame["X"], frame["Y"], frame[component], cmap="jet",
                        norm=norm, rcount=81, ccount=81, linewidth=0,
                        antialiased=True, rasterized=True)
        prefix = "Re" if component == "psi_re" else "Im"
        ax.set_title(r"%s($\psi$) on $z=0$ at $t=%g$" % (prefix, frame["time"]), fontsize=9)
        ax.set_xlabel("x/a.u.", fontsize=8, labelpad=2)
        ax.set_ylabel("y/a.u.", fontsize=8, labelpad=2)
        ax.set_zlabel(r"$\psi$", fontsize=8, labelpad=2)
        ax.set_zlim(-bound, bound)
        ax.tick_params(labelsize=7, pad=0)
        ax.view_init(elev=38, azim=-135)
        ax.set_box_aspect((1, 1, 1))
    scalar = cm.ScalarMappable(norm=norm, cmap="jet")
    scalar.set_array([])
    cax = fig.add_axes([0.92, 0.12, 0.015, 0.76])
    colorbar = fig.colorbar(scalar, cax=cax)
    colorbar.ax.tick_params(labelsize=8)
    fig.subplots_adjust(left=0.03, right=0.90, bottom=0.06, top=0.95,
                        wspace=0.08, hspace=0.16)
    save(fig, output, "example53_" + component)


def main(data, output, panels="all"):
    source = data / "on"
    if not source.is_dir():
        raise FileNotFoundError("Expected a completed run at " + str(source))
    inputs = [path for path in source.iterdir() if path.is_file() and path.name != ".run.lock"]
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs}
    summary, configuration = read_json(source, "summary.json"), read_json(source, "configuration.json")
    settings = configuration["settings"]
    assert summary["status"] == "completed" and summary["completed_steps"] == 35
    assert summary["final_time"] == 7.0 and configuration["target_steps"] == 35
    assert (settings["k"], settings["order"], settings["dt"], settings["elements"]) == (1, 1, 0.2, 24433)
    assert settings["enforce_invariants"] and settings["newton_stopping"] == "residual_and_update_as_example52"
    assert settings["predictor"] and settings["guess"] == "unconstrained_prediction"
    assert settings["energy_quadrature_order"] == 8
    assert hashes["mesh.vol"] == settings["mesh_sha256"]
    # For archived runs the runtime wrapper predates packaging.
    archived = source == ROOT / "data/example53/on"
    manifest = read_json(ROOT, "manifest.json") if archived else None
    for name, expected in settings["source_sha256"].items():
        source_file = RUN_ROOT / name
        if name == "gauss_legendre.py":
            source_file = RUN_ROOT.parent / "Packages" / "gauss_quadrature" / name
        if archived and name == "example53_runtime.py":
            expected = manifest[source_file.relative_to(ROOT).as_posix()]
        assert hashlib.sha256(source_file.read_bytes()).hexdigest() == expected, name
    steps, history, multipliers = read_csv(source, "steps.csv"), read_csv(source, "mass_energy_history.csv"), read_csv(source, "lambda_history.csv")
    assert [int(row["step"]) for row in steps] == list(range(1, 36))
    assert all(row["converged"] == "True" and 0 <= float(row["residual_norm"]) <= 1e-10
               and 0 <= float(row["step_norm"]) <= 1e-10 for row in steps)
    assert max(float(row["max_periodic_trace_jump"]) for row in steps) < 1e-8
    assert sum(int(row["newton_iterations"]) for row in steps) == summary["total_newton_iterations"]
    for column, key in (("method_seconds", "completed_method_seconds"),
                        ("step_seconds", "completed_step_seconds")):
        np.testing.assert_allclose(sum(float(row[column]) for row in steps), summary[key], rtol=1e-12)
    np.testing.assert_allclose(np.cumsum([float(row["step_seconds"]) for row in steps]),
                               [float(row["elapsed_seconds"]) for row in steps], rtol=1e-12)
    assert len(history) == 36 and len(multipliers) == 35
    times = np.array([float(row["t"]) for row in history])
    np.testing.assert_allclose(times, np.arange(36) * 0.2, rtol=0, atol=1e-12)
    interval_times = np.array([float(row["t"]) for row in multipliers])
    np.testing.assert_allclose(interval_times, times[1:], rtol=0, atol=1e-12)
    np.testing.assert_allclose([float(row["t"]) for row in steps], times[1:], rtol=0, atol=1e-12)
    with np.load(str(source / "checkpoint.npz"), allow_pickle=False) as checkpoint:
        state = json.loads(str(checkpoint["metadata"].item()))
        assert state["completed_steps"] == 35 and state["settings"] == settings
        assert len(state["history"]) == 36 and len(state["steps"]) == 35
        for row, saved in zip(history, state["history"]):
            for key, value in row.items():
                assert float(value) == saved[key]
        for name in ("psi_re", "psi_im", "A", "E"):
            assert np.isfinite(checkpoint[name]).all()
    values = {key: np.array([float(row[key]) for row in history]) for key in ("mass", "energy")}
    errors = {key: np.abs(value - value[0]) for key, value in values.items()}
    for key in values:
        assert np.isfinite(values[key]).all()
        np.testing.assert_allclose(errors[key], [float(row[key + "_error"]) for row in history], rtol=1e-10, atol=1e-16)
        np.testing.assert_allclose(errors[key].max(), summary["max_" + key + "_drift"], rtol=1e-10, atol=1e-16)
    if panels != "fields":
        plot_multipliers(multipliers, steps, summary, output)
    if panels == "other":
        return
    snapshots = []
    for time in range(8):
        rows = read_csv(source, "slice_z0_t_%dp0.csv" % time)
        assert all(float(row["z"]) == 0 for row in rows)
        pairs = [(float(row["x"]), float(row["y"])) for row in rows]
        xs, ys = sorted({pair[0] for pair in pairs}), sorted({pair[1] for pair in pairs})
        assert len(xs) == len(ys) == 81 and len(set(pairs)) == len(rows) == 81 * 81
        np.testing.assert_allclose(xs, np.linspace(-5, 5, 81), rtol=0, atol=1e-12)
        np.testing.assert_allclose(ys, np.linspace(-5, 5, 81), rtol=0, atol=1e-12)
        lookup = {(float(row["x"]), float(row["y"])): row for row in rows}
        X, Y = np.meshgrid(xs, ys)
        frame = dict(time=time, X=X, Y=Y)
        for component in ("psi_re", "psi_im"):
            frame[component] = np.array([[float(lookup[x, y][component]) for x in xs] for y in ys])
            assert np.isfinite(frame[component]).all()
        snapshots.append(frame)
    # The original manuscript uses Matplotlib's sans-serif style for these panels.
    plt.rcdefaults()
    plt.rcParams.update({"pdf.fonttype": 42})
    for component in ("psi_re", "psi_im"):
        wavefunction(snapshots, component, output)
    for drift, name in ((False, "mass_energy"), (True, "mass_energy_error")):
        fig, axes = plt.subplots(2, 1, figsize=(8, 6), dpi=180, sharex=True)
        for ax, key, symbol, color in zip(axes, ("mass", "energy"), ("M", "E"), COLORS):
            series = errors[key] if drift else values[key]
            # Zero has no logarithm; the floor affects display only, not the data.
            displayed = np.maximum(series, LOG_FLOOR) if drift else series
            line, = ax.plot(times, displayed, color=color, linewidth=1.4, marker="o", markersize=2.5)
            np.testing.assert_array_equal(line.get_ydata(), displayed)
            ax.set_title(key.title() + (" Error" if drift else " Evolution"), fontsize=10)
            ax.set_ylabel(r"$|%s(t)-%s(0)|$" % (symbol, symbol) if drift else key.title())
            ax.grid(alpha=0.25)
            if drift:
                ax.set_yscale("log")
                upper = 10.0 ** np.ceil(np.log10(max(float(series.max()) * 1.05, 1e-13)))
                ax.set_ylim(LOG_FLOOR, upper)
            else:
                ax.set_ylim((0.5, 1.5) if key == "mass" else (-0.9, -0.1))
                ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
                ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        axes[1].set_xlabel("t")
        fig.tight_layout()
        save(fig, output, "example53_" + name)
    assert hashes == {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs}
