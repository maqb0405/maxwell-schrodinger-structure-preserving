"""Plot Lagrange multiplier histories for Example 5.4."""

import csv
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MaxNLocator


ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "example54_outputs")


def load_history(path):
    times, lambda1, lambda2 = [], [], []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            times.append(float(row["t"]))
            lambda1.append(float(row["lambda_1"]))
            lambda2.append(float(row["lambda_2"]))
    return np.array(times), np.array(lambda1), np.array(lambda2)


def scaled_limits(values, scale):
    scaled = values / scale
    ymin = float(np.min(scaled))
    ymax = float(np.max(scaled))
    pad = max(0.08 * (ymax - ymin), 1.0)
    lo = math.floor((ymin - pad) / 5.0) * 5.0
    hi = math.ceil((ymax + pad) / 5.0) * 5.0
    if lo == hi:
        lo -= 5.0
        hi += 5.0
    return lo * scale, hi * scale


def choose_scale(values):
    max_abs = float(np.max(np.abs(values)))
    if max_abs == 0.0:
        return 1.0
    return 10.0 ** math.floor(math.log10(max_abs))


def plot_one(path, times, values, label):
    scale = choose_scale(values)
    scale_power = int(round(math.log10(scale))) if scale != 1.0 else 0

    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "axes.unicode_minus": False,
        }
    )
    fig, ax = plt.subplots(figsize=(6.2, 4.3), dpi=220)
    ax.plot(
        times,
        values,
        color="#1f77b4",
        linewidth=1.35,
        marker="o",
        markersize=3.4,
        markeredgewidth=0.0,
    )
    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.45)
    ax.set_xlim(float(times[0]), float(times[-1]))
    ax.set_ylim(*scaled_limits(values, scale))
    ax.set_xlabel(r"$t$", fontsize=12)
    ax.set_ylabel(label, fontsize=12)
    ax.set_title(label, fontsize=13, pad=8)
    ax.grid(True, color="#d0d0d0", linewidth=0.65, alpha=0.55)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y / scale:g}"))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.tick_params(labelsize=10)
    ax.text(
        0.0,
        1.015,
        f"1e{scale_power}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    times, lambda1, lambda2 = load_history(os.path.join(DATA_DIR, "lambda_history.csv"))
    out1 = os.path.join(DATA_DIR, "example54_lambda1.png")
    out2 = os.path.join(DATA_DIR, "example54_lambda2.png")
    plot_one(out1, times, lambda1, r"$\lambda_1$")
    plot_one(out2, times, lambda2, r"$\lambda_2$")
    print(out1)
    print(out2)


if __name__ == "__main__":
    main()
