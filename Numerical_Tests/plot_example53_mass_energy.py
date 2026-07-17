"""Plot mass and energy diagnostics for Example 5.3."""

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter, MaxNLocator


ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "example53_outputs")


def read_history(path):
    t, mass, energy, mass_err, energy_err = [], [], [], [], []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t.append(float(row["t"]))
            mass.append(float(row["mass"]))
            energy.append(float(row["energy"]))
            mass_err.append(float(row["mass_error"]))
            energy_err.append(float(row["energy_error"]))
    return (
        np.array(t),
        np.array(mass),
        np.array(energy),
        np.array(mass_err),
        np.array(energy_err),
    )


def save_mass_energy(path, t, mass, energy):
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), dpi=180, sharex=True)

    axes[0].plot(t, mass, marker="o", markersize=2.5, linewidth=1.4, color="#1f77b4")
    axes[0].set_title("Mass Evolution", fontsize=10)
    axes[0].set_ylabel("Mass")
    axes[0].grid(alpha=0.25)
    axes[0].set_ylim(0.5, 1.5)
    axes[0].yaxis.set_major_locator(MaxNLocator(nbins=5))
    axes[0].yaxis.set_major_formatter(FormatStrFormatter("%.1f"))

    axes[1].plot(t, energy, marker="o", markersize=2.5, linewidth=1.4, color="#d62728")
    axes[1].set_title("Energy Evolution", fontsize=10)
    axes[1].set_xlabel("t")
    axes[1].set_ylabel("Energy")
    axes[1].grid(alpha=0.25)
    axes[1].set_ylim(-0.9, -0.1)
    axes[1].yaxis.set_major_locator(MaxNLocator(nbins=5))
    axes[1].yaxis.set_major_formatter(FormatStrFormatter("%.1f"))

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_error(path, t, mass_err, energy_err):
    floor = 1.0e-18
    mass_err = np.maximum(mass_err, floor)
    energy_err = np.maximum(energy_err, floor)

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), dpi=180, sharex=True)

    axes[0].plot(t, mass_err, marker="o", markersize=2.5, linewidth=1.4, color="#1f77b4")
    axes[0].set_title("Mass Error", fontsize=10)
    axes[0].set_ylabel(r"$|M(t)-M(0)|$")
    axes[0].set_yscale("log")
    axes[0].set_ylim(floor, max(1.0e-13, mass_err.max() * 3.0))
    axes[0].grid(alpha=0.25)

    axes[1].plot(t, energy_err, marker="o", markersize=2.5, linewidth=1.4, color="#d62728")
    axes[1].set_title("Energy Error", fontsize=10)
    axes[1].set_xlabel("t")
    axes[1].set_ylabel(r"$|E(t)-E(0)|$")
    axes[1].set_yscale("log")
    axes[1].set_ylim(floor, max(1.0e-9, energy_err.max() * 3.0))
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    t, mass, energy, mass_err, energy_err = read_history(
        os.path.join(DATA_DIR, "mass_energy_history.csv")
    )
    mass_energy_path = os.path.join(DATA_DIR, "example53_mass_energy.png")
    error_path = os.path.join(DATA_DIR, "example53_mass_energy_error.png")
    save_mass_energy(mass_energy_path, t, mass, energy)
    save_error(error_path, t, mass_err, energy_err)
    print(mass_energy_path)
    print(error_path)


if __name__ == "__main__":
    main()
