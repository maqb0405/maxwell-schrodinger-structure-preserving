"""Plot mass and energy values on [0, 0.5] for the manuscript Example 5.2."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, ScalarFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/example52/interval"
HERE = ROOT / "figures/example52"


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    source = SOURCE / "mass_energy_0_0p5.csv"
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    with source.open(encoding="utf-8", newline="") as stream:
        records = [{key: float(value) for key, value in row.items()}
                   for row in csv.DictReader(stream)]
    with (SOURCE / "verification.json").open(encoding="utf-8") as stream:
        verified = json.load(stream)
    assert verified["parameters"]["Ns"] == 24 and verified["parameters"]["dt"] == 0.025
    times = np.array([row["time"] for row in records])
    nodes = np.array([bool(row["is_time_node"]) for row in records])
    np.testing.assert_allclose(times, np.linspace(0, 0.5, 4001), rtol=0, atol=1e-14)
    np.testing.assert_allclose(times[nodes], np.linspace(0, 0.5, 21), rtol=0, atol=1e-14)
    plt.rcdefaults()
    plt.rcParams.update({"pdf.fonttype": 42, "savefig.facecolor": "white",
                         "font.family": "Times New Roman", "mathtext.fontset": "stix",
                         "axes.unicode_minus": False, "font.size": 13})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, name, symbol, color, marker in zip(
            axes, ("mass", "energy"), ("M", "E"), ("#1565c0", "#ef6c00"), ("o", "s")):
        values = np.array([row[name] for row in records])
        assert np.isfinite(values).all()
        np.testing.assert_allclose(values - verified["initial_" + name],
                                   [row[name + "_defect"] for row in records], rtol=0, atol=1e-14)
        line, = ax.plot(times, values, color=color, linewidth=1.8, label="Within the intervals")
        ax.plot(times[nodes], values[nodes], linestyle="none", color=color,
                marker=marker, markersize=5.5, markerfacecolor="white", markeredgewidth=1.2,
                clip_on=False, label="Time nodes")
        np.testing.assert_array_equal(line.get_ydata(), values)
        ax.set_title(name.title() + " Evolution")
        ax.set_xlabel(r"$t$")
        ax.set_ylabel(r"$%s(t)$" % symbol)
        ax.set_xlim(0, 0.5)
        ax.set_xticks(np.linspace(0, 0.5, 6))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        span = float(np.ptp(values))
        ax.set_ylim(values.min() - 0.08 * span, values.max() + 0.30 * span)
        formatter = ScalarFormatter(useOffset=False)
        formatter.set_scientific(False)
        ax.yaxis.set_major_formatter(formatter)
        ax.grid(True, color="#d0d0d0", linewidth=0.65, alpha=0.65)
        ax.legend(loc="upper left", fontsize=11)
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(str(HERE / ("mass_energy_0_0p5." + extension)), dpi=220, bbox_inches="tight")
    plt.close(fig)
    assert source_hash == hashlib.sha256(source.read_bytes()).hexdigest()
    print("Saved mass_energy_0_0p5.png and .pdf from 4001 stored values.")


if __name__ == "__main__":
    main()
