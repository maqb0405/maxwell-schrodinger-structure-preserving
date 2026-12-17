"""Plot mass and energy diagnostics for Example 5.4."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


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
