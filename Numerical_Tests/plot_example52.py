import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, ScalarFormatter


ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUT_NAME = sys.argv[1] if len(sys.argv) > 1 else "example52_outputs"
OUTPUT_DIR = os.path.join(ROOT, OUTPUT_NAME)


def read_csv_columns(path, columns):
    data = {name: [] for name in columns}
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for name in columns:
                data[name].append(float(row[name]))
    return data


def setup_style():
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "font.size": 13,
        }
    )


def scaled_limits(values, scale):
    scaled = [v / scale for v in values]
    ymin = min(scaled)
    ymax = max(scaled)
    if abs(ymax - ymin) < 1e-14:
        pad = max(1.0, abs(ymax) * 0.2)
    else:
        pad = 0.12 * (ymax - ymin)
    return (ymin - pad) * scale, (ymax + pad) * scale


def plot_lambda_one(times, values, scale, title, ylabel, output_name):
    setup_style()
    fig, ax = plt.subplots(figsize=(8.2, 5.1), dpi=220)
    ax.plot(
        times,
        values,
        color="#1f77b4",
        marker="o",
        markersize=4.0,
        linewidth=1.8,
    )
    ax.axhline(0.0, color="0.45", linewidth=0.9)
    ax.set_xlim(min(times), max(times))
    ax.set_ylim(*scaled_limits(values, scale))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y / scale:g}"))
    ax.set_title(title, fontsize=18, pad=9)
    ax.set_xlabel(r"$t$", fontsize=17)
    ax.set_ylabel(ylabel, fontsize=17)
    ax.grid(True, color="#d0d0d0", linewidth=0.65, alpha=0.75)
    ax.text(
        0.0,
        1.02,
        f"1e{int(round(__import__('math').log10(scale)))}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=14,
    )
    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, output_name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def apply_plain_axis(ax):
    formatter = ScalarFormatter(useOffset=False)
    formatter.set_scientific(False)
    ax.yaxis.set_major_formatter(formatter)


def plot_mass_energy(times, masses, energies):
    setup_style()
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 7.2), dpi=220, sharex=True)

    axes[0].plot(times, masses, color="#1565c0", marker="o", markersize=3.5, linewidth=1.8)
    axes[0].set_ylabel("Mass")
    axes[0].set_title("Mass Evolution")
    axes[0].set_ylim(1.5, 2.5)
    axes[0].set_yticks([1.6, 1.8, 2.0, 2.2, 2.4])
    apply_plain_axis(axes[0])
    axes[0].grid(True, color="#d0d0d0", linewidth=0.65, alpha=0.65)

    axes[1].plot(times, energies, color="#ef6c00", marker="s", markersize=3.5, linewidth=1.8)
    axes[1].set_xlabel(r"$t$")
    axes[1].set_ylabel("Energy")
    axes[1].set_title("Energy Evolution")
    axes[1].set_ylim(30.35, 31.25)
    axes[1].set_yticks([30.4, 30.6, 30.8, 31.0, 31.2])
    apply_plain_axis(axes[1])
    axes[1].grid(True, color="#d0d0d0", linewidth=0.65, alpha=0.65)

    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, "example52_mass_energy.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    lambda_data = read_csv_columns(
        os.path.join(OUTPUT_DIR, "lambda_history.csv"),
        ["t", "lambda_1", "lambda_2"],
    )
    mass_energy = read_csv_columns(
        os.path.join(OUTPUT_DIR, "mass_energy_history.csv"),
        ["t", "mass", "energy"],
    )

    outputs = [
        plot_lambda_one(
            lambda_data["t"],
            lambda_data["lambda_1"],
            1e-3,
            r"$\lambda_1$",
            r"$\lambda_1$",
            "example52_lambda1.png",
        ),
        plot_lambda_one(
            lambda_data["t"],
            lambda_data["lambda_2"],
            1e-4,
            r"$\lambda_2$",
            r"$\lambda_2$",
            "example52_lambda2.png",
        ),
        plot_mass_energy(mass_energy["t"], mass_energy["mass"], mass_energy["energy"]),
    ]
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
