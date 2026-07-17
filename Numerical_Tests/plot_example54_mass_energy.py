"""Plot mass and energy diagnostics for Example 5.4."""

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter, MaxNLocator


ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "example54_outputs")


def load_history(path):
    times, masses, energies, mass_err, energy_err = [], [], [], [], []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            times.append(float(row["t"]))
            masses.append(float(row["mass"]))
            energies.append(float(row["energy"]))
            mass_err.append(float(row["mass_error"]))
            energy_err.append(float(row["energy_error"]))
    return (
        np.array(times),
        np.array(masses),
        np.array(energies),
        np.array(mass_err),
        np.array(energy_err),
    )


def style_axes(ax):
    ax.grid(True, color="#d8d8d8", linewidth=0.7, alpha=0.8)
    ax.tick_params(labelsize=10)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)


def nice_limits(values, min_pad=0.5, rel_pad=0.08):
    vmin = float(np.min(values))
    vmax = float(np.max(values))
    span = vmax - vmin
    pad = max(rel_pad * span, min_pad)
    return vmin - pad, vmax + pad


def plot_values(path, times, masses, energies):
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm"})
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 7.0), sharex=True, facecolor="white")

    axes[0].plot(times, masses, color="#1565c0", linewidth=2.0)
    axes[0].scatter(times, masses, color="#1565c0", s=12, zorder=3)
    axes[0].set_ylabel("Mass", fontsize=12)
    axes[0].set_title("Mass Evolution", fontsize=13)
    axes[0].set_ylim(*nice_limits(masses))
    axes[0].yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    axes[0].yaxis.set_major_locator(MaxNLocator(nbins=6))
    style_axes(axes[0])

    axes[1].plot(times, energies, color="#d94801", linewidth=2.0)
    axes[1].scatter(times, energies, color="#d94801", s=12, zorder=3)
    axes[1].set_xlabel("t", fontsize=12)
    axes[1].set_ylabel("Energy", fontsize=12)
    axes[1].set_title("Energy Evolution", fontsize=13)
    axes[1].set_ylim(*nice_limits(energies))
    axes[1].yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    axes[1].yaxis.set_major_locator(MaxNLocator(nbins=6))
    style_axes(axes[1])

    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_errors(path, times, mass_err, energy_err):
    floor = 1.0e-18
    mass_vals = np.maximum(np.array(mass_err, dtype=float), floor)
    energy_vals = np.maximum(np.array(energy_err, dtype=float), floor)

    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm"})
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 7.2), sharex=True, facecolor="white")

    axes[0].plot(times, mass_vals, color="#1565c0", linewidth=2.0)
    axes[0].scatter(times, mass_vals, color="#1565c0", s=12, zorder=3)
    axes[0].set_yscale("log")
    axes[0].set_ylim(floor, max(float(np.max(mass_vals)) * 5.0, 1.0e-16))
    axes[0].set_ylabel(r"$|M(t)-M(0)|$", fontsize=12)
    axes[0].set_title("Mass Error", fontsize=13)
    style_axes(axes[0])

    axes[1].plot(times, energy_vals, color="#d94801", linewidth=2.0)
    axes[1].scatter(times, energy_vals, color="#d94801", s=12, zorder=3)
    axes[1].set_yscale("log")
    axes[1].set_ylim(floor, max(float(np.max(energy_vals)) * 5.0, 1.0e-12))
    axes[1].set_xlabel("t", fontsize=12)
    axes[1].set_ylabel(r"$|E(t)-E(0)|$", fontsize=12)
    axes[1].set_title("Energy Error", fontsize=13)
    style_axes(axes[1])

    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    csv_path = os.path.join(DATA_DIR, "mass_energy_history.csv")
    times, masses, energies, mass_err, energy_err = load_history(csv_path)
    value_path = os.path.join(DATA_DIR, "example54_mass_energy.png")
    error_path = os.path.join(DATA_DIR, "example54_mass_energy_error.png")
    plot_values(value_path, times, masses, energies)
    plot_errors(error_path, times, mass_err, energy_err)
    print(value_path)
    print(error_path)


if __name__ == "__main__":
    main()
