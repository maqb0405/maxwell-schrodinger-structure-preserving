"""Plot Lagrange multiplier histories for Example 5.3."""

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator


ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "example53_outputs")
SCALE = 1.0e-6


def read_lambda_history(path):
    times = []
    lambda1 = []
    lambda2 = []
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            times.append(float(row["t"]))
            lambda1.append(float(row["lambda_1"]))
            lambda2.append(float(row["lambda_2"]))
    return times, lambda1, lambda2


def nice_limits(values, scale):
    scaled = [v / scale for v in values]
    ymin = min(scaled)
    ymax = max(scaled)
    if ymin == ymax:
        pad = max(1.0, abs(ymin) * 0.25)
    else:
        pad = 0.12 * (ymax - ymin)
    return (ymin - pad) * scale, (ymax + pad) * scale


def plot_one(path, times, values, label, fixed_scaled_ticks=None):
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "font.size": 14,
        }
    )

    fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=220)
    ax.plot(
        times,
        values,
        color="#1f77b4",
        marker="o",
        markersize=4.0,
        linewidth=1.8,
    )
    ax.axhline(0.0, color="0.45", linewidth=0.9)
    ax.set_title(label, fontsize=18, pad=10)
    ax.set_xlabel(r"$t$", fontsize=18)
    ax.set_ylabel(label, fontsize=18)
    ax.set_xlim(min(times), max(times))
    if fixed_scaled_ticks is None:
        ax.set_ylim(*nice_limits(values, SCALE))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    else:
        ax.set_ylim(min(fixed_scaled_ticks) * SCALE, max(fixed_scaled_ticks) * SCALE)
        ax.set_yticks([tick * SCALE for tick in fixed_scaled_ticks])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y / SCALE:g}"))
    ax.grid(True, color="#d0d0d0", linewidth=0.65, alpha=0.75)
    ax.text(
        0.0,
        1.02,
        "1e-6",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=15,
    )
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    times, lambda1, lambda2 = read_lambda_history(os.path.join(DATA_DIR, "lambda_history.csv"))
    lambda1_path = os.path.join(DATA_DIR, "example53_lambda1.png")
    lambda2_path = os.path.join(DATA_DIR, "example53_lambda2.png")
    plot_one(lambda1_path, times, lambda1, r"$\lambda_1$", fixed_scaled_ticks=[-6, -3, 0, 3, 6])
    plot_one(lambda2_path, times, lambda2, r"$\lambda_2$")
    print(lambda1_path)
    print(lambda2_path)


if __name__ == "__main__":
    main()
