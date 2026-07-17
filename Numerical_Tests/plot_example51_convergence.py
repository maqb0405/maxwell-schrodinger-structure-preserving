"""Regenerate the six convergence plots for Example 5.1."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "example51_outputs" / "convergence_errors.csv"
OUTPUT_DIR = ROOT / "example51_outputs"
COMPONENTS = [
    ("err_A", "A", "A"),
    ("err_E", "E", "E"),
    ("err_psi", r"$\Psi$", "psi"),
]


def read_results(path):
    results = {2: [], 3: []}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            k = int(row["k"])
            results.setdefault(k, []).append(
                {
                    "N_T": int(row["N_T"]),
                    "dt": float(row["dt"]),
                    "err_psi": float(row["err_psi"]),
                    "err_A": float(row["err_A"]),
                    "err_E": float(row["err_E"]),
                }
            )
    for rows in results.values():
        rows.sort(key=lambda item: item["N_T"])
    return results


def reference_curve(steps, errors, order, factor=1.8):
    largest_step = float(np.max(steps))
    largest_error = errors[int(np.argmax(steps))]
    return factor * largest_error * (steps / largest_step) ** order


def plot_component(k, rows, error_key, component_label, output_stem):
    steps = np.array([row["dt"] for row in rows], dtype=float)
    errors = np.array([row[error_key] for row in rows], dtype=float)
    order = 3 if k == 2 else 4
    reference = reference_curve(steps, errors, order)

    fig, ax = plt.subplots(figsize=(4.25, 3.45), dpi=220)
    ax.loglog(
        steps,
        errors,
        marker="o",
        markersize=4.7,
        linewidth=1.65,
        color="#1f77b4",
        label=fr"{component_label} error",
    )
    ax.loglog(
        steps,
        reference,
        linewidth=1.65,
        color="#ff7f0e",
        label=fr"$O(\tau^{order})$",
    )

    ax.set_title(f"k={k}", pad=10)
    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel("Error")
    ax.set_xlim(0.095, 0.265)
    ax.xaxis.set_major_locator(FixedLocator([1 / 10, 1 / 8, 1 / 6, 1 / 4]))
    ax.set_xticklabels(["1/10", "1/8", "1/6", "1/4"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="major", color="#d7d7d7", linewidth=1.0, alpha=0.6)
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()

    output_path = OUTPUT_DIR / f"4-6-8-10_k{k}_{output_stem}.png"
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def main():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "mathtext.fontset": "dejavusans",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 11,
            "axes.unicode_minus": False,
        }
    )
    results = read_results(DATA_PATH)
    for k in (2, 3):
        if [row["N_T"] for row in results[k]] != [4, 6, 8, 10]:
            raise ValueError(f"Incomplete Example 5.1 data for k={k}")
        for error_key, component_label, output_stem in COMPONENTS:
            path = plot_component(
                k,
                results[k],
                error_key,
                component_label,
                output_stem,
            )
            print(f"Saved {path}")


if __name__ == "__main__":
    main()
