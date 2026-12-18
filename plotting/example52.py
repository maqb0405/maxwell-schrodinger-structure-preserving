"""Build manuscript figures from the completed corrected Example 5.2 run.

This is post-processing only: no field equations are solved or data modified.
"""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, ScalarFormatter
import numpy as np

COLORS = ("#1565c0", "#ef6c00")
LOG_FLOOR = 1.0e-18


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def setup_style(serif=True):
    plt.rcdefaults()
    plt.rcParams.update({"pdf.fonttype": 42, "savefig.facecolor": "white"})
    if serif:
        plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix",
                             "axes.unicode_minus": False, "font.size": 13})


def save(fig, output, name, dpi=220):
    fig.savefig(output / ("example52_" + name + ".png"), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_multipliers(steps, output):
    setup_style()
    interval_times = np.array([float(row["end_time"]) for row in steps])
    assert np.all(np.diff(interval_times) > 0) and interval_times[0] > 0
    # Show the zero initial value without changing the recorded interval values.
    plot_times = np.r_[0.0, interval_times]
    for index in (1, 2):
        recorded = np.array([float(row["lambda" + str(index)]) for row in steps])
        assert np.isfinite(recorded).all()
        series = np.r_[0.0, recorded]
        fig, ax = plt.subplots(figsize=(8.2, 5.1))
        line, = ax.plot(plot_times, series, color="#1f77b4", marker="o", markersize=4.0, linewidth=1.8)
        np.testing.assert_array_equal(line.get_xdata()[1:], interval_times)
        np.testing.assert_array_equal(line.get_ydata()[1:], recorded)
        ax.axhline(0, color="0.45", linewidth=0.9)
        ax.set_xlim(0, 1)
        scale = 10.0 ** np.floor(np.log10(np.max(np.abs(series))))
        low, high = float(series.min()), float(series.max())
        pad = 0.12 * (high - low) if high > low else scale
        ax.set_ylim(low - pad, high + pad)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: "%g" % (y / scale)))
        label = r"$\lambda_%d$" % index
        ax.set_title(label, fontsize=18, pad=9)
        ax.set_xlabel(r"$t$", fontsize=17)
        ax.set_ylabel(label, fontsize=17)
        ax.grid(True, color="#d0d0d0", linewidth=0.65, alpha=0.75)
        ax.text(0, 1.02, "1e%d" % round(np.log10(scale)), transform=ax.transAxes,
                ha="left", va="bottom", fontsize=14)
        fig.tight_layout()
        save(fig, output, "lambda" + str(index))


def long_time(source, output):
    with (source / "results.json").open(encoding="utf-8") as stream:
        records = json.load(stream)
    assert len(records) == 2 and {record["constrained"] for record in records} == {True, False}
    datasets = {}
    for record in records:
        assert record["status"] == "completed" and record["completed_steps"] == 1000
        assert (record["k"], record["space_order"], record["dt"], record["T"]) == (2, 1, 0.1, 100)
        path = source / record["directory"] / "invariants.csv"
        nodes = [row for row in read_csv(path) if row["location"] == "node"]
        assert len(nodes) == 1001
        times = np.array([float(row["time"]) for row in nodes])
        np.testing.assert_allclose(times, np.arange(1001) * 0.1, rtol=0, atol=2e-14)
        branch = "on" if record["constrained"] else "off"
        data = {"time": times}
        for key in ("mass", "energy"):
            values = np.array([float(row[key]) for row in nodes])
            assert np.isfinite(values).all()
            data[key] = np.abs(values - values[0])
            np.testing.assert_array_equal(data[key], [abs(float(row[key + "_defect"])) for row in nodes])
            np.testing.assert_allclose(data[key].max(), record["max_node_" + key + "_defect"], rtol=1e-12)
        datasets[branch] = data
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, key, symbol, low in zip(axes, ("mass", "energy"), ("M", "E"), (-16, -14)):
        data = datasets["on"]
        displayed = np.where(data[key] > 0, data[key], np.nan)
        # All 1001 nodes are retained; only marker placement is spaced out.
        line, = ax.plot(data["time"], displayed, color=COLORS[0], marker="o",
                        markevery=50, markersize=3.5, linewidth=1.4, linestyle="-")
        np.testing.assert_array_equal(line.get_ydata(), displayed)
        ax.set_title(key.title() + " Error")
        ax.set_xlabel(r"$t$")
        ax.set_ylabel(r"$|%s(t)-%s(0)|$" % (symbol, symbol))
        ax.set_xlim(0, 100)
        ax.set_xticks(np.arange(0, 101, 20))
        ax.set_yscale("log")
        ticks = [10.0 ** exponent for exponent in range(low, low + 6)]
        ax.set_yticks(ticks)
        ax.set_ylim(ticks[0], ticks[-1])
        ax.grid(True, color="#d0d0d0", linewidth=0.65, alpha=0.65)
    fig.tight_layout()
    save(fig, output, "long_time")


def main(data, output, panels="all"):
    source = data / "fields"
    with (source / "results.json").open(encoding="utf-8") as stream:
        records = json.load(stream)
    assert len(records) == 1
    record = records[0]
    assert record["status"] == "completed" and record["constrained"]
    assert (record["k"], record["space_order"], record["dt"], record["T"]) == (2, 1, 0.025, 1)
    with (source / "configuration.json").open(encoding="utf-8") as stream:
        config = json.load(stream)
    assert config["mesh"]["elements"] == 1346
    directory = source / record["directory"]
    nodes = [row for row in read_csv(directory / "invariants.csv") if row["location"] == "node"]
    steps = read_csv(directory / "steps.csv")
    assert len(nodes) == 41 and len(steps) == 40
    assert all(row["converged"] == "True" and float(row["residual_norm"]) <= 1e-10 for row in steps)
    times = np.array([float(row["time"]) for row in nodes])
    np.testing.assert_allclose(times, np.linspace(0, 1, 41), rtol=0, atol=1e-12)
    values = {key: np.array([float(row[key]) for row in nodes]) for key in ("mass", "energy")}
    defects = {key: np.abs(series - series[0]) for key, series in values.items()}
    for key in values:
        assert np.isfinite(values[key]).all()
        np.testing.assert_allclose(defects[key], [abs(float(row[key + "_defect"])) for row in nodes],
                                   rtol=1e-10, atol=1e-14)
    if panels != "fields":
        plot_multipliers(steps, output)
        long_time(data / "long_time", output)
    if panels == "other":
        return
    snapshots = []
    for item in record["snapshots"]:
        with np.load(str(directory / item["file"]), allow_pickle=False) as archive:
            frame = {key: archive[key].copy() for key in archive.files}
        assert all(np.isfinite(value).all() for value in frame.values())
        snapshots.append(frame)
    assert [float(frame["time"]) for frame in snapshots] == [0, 0.25, 0.5, 0.75, 1]
    setup_style(serif=False)
    fig, axes = plt.subplots(3, 5, figsize=(18, 9))
    for row, (key, label, cmap) in enumerate((
            ("density", r"$|\psi_h|^2$", "viridis"),
            ("A_magnitude", r"$|A_h|$", "magma"),
            ("E_magnitude", r"$|E_h|$", "plasma"))):
        maximum = max(float(np.max(frame[key])) for frame in snapshots)
        for col, frame in enumerate(snapshots):
            ax = axes[row, col]
            picture = ax.pcolormesh(frame["x"], frame["y"], frame[key], shading="auto",
                                   cmap=cmap, vmin=0, vmax=maximum, rasterized=True)
            ax.set_aspect("equal")
            ax.set_xticks(np.linspace(0, 1, 6))
            ax.set_yticks(np.linspace(0, 1, 6))
            ax.set_title("t = %.2f" % float(frame["time"]))
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            if col == 0:
                ax.text(-0.33, 0.5, label, transform=ax.transAxes, rotation=90,
                        ha="center", va="center", fontsize=12)
            fig.colorbar(picture, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(pad=1.2, w_pad=2.4, h_pad=1.4)
    save(fig, output, "evolution", dpi=200)

    for drift, name in ((False, "mass_energy"), (True, "mass_energy_error")):
        setup_style(serif=not drift)
        fig, axes = plt.subplots(2, 1, figsize=(8.4, 7.2), sharex=True)
        for ax, key, symbol, color, marker in zip(axes, ("mass", "energy"), ("M", "E"), COLORS, ("o", "s")):
            series = defects[key] if drift else values[key]
            displayed = np.maximum(series, LOG_FLOOR) if drift else series
            line, = ax.plot(times, displayed, color=color, linewidth=1.8, marker=marker,
                            markersize=6 if drift else 3.5)
            np.testing.assert_array_equal(line.get_ydata(), displayed)
            ax.set_title(key.title() + (" Error" if drift else " Evolution"))
            ax.set_ylabel(r"$|%s(t)-%s(0)|$" % (symbol, symbol) if drift else key.title())
            ax.grid(True, color="#d0d0d0", linewidth=0.65, alpha=0.65)
            if drift:
                ax.set_yscale("log")
            else:
                bounds = (1.5, 2.5) if key == "mass" else (30.35, 31.25)
                assert bounds[0] < series.min() <= series.max() < bounds[1]
                ax.set_ylim(*bounds)
                ax.set_yticks([1.6, 1.8, 2.0, 2.2, 2.4] if key == "mass" else [30.4, 30.6, 30.8, 31.0, 31.2])
                formatter = ScalarFormatter(useOffset=False)
                formatter.set_scientific(False)
                ax.yaxis.set_major_formatter(formatter)
        axes[1].set_xlabel("t" if drift else r"$t$")
        fig.tight_layout()
        save(fig, output, name, dpi=180 if drift else 220)

