"""Render Figure 1 from the four fixed-reference rows printed in Tables 1 and 2."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter, NullLocator

from runners.convergence import COUNTS


def plot(k, rows, output):
    ordered = rows[::-1]
    tau = 1/np.array(COUNTS[::-1], dtype=float)
    for f in ("A", "E", "psi"):
        values = np.array([r["err_"+f] for r in ordered])
        slope = 2*k
        guide = (1.8*np.max(values/tau**slope))*tau**slope
        fig, ax = plt.subplots(figsize=(4.25, 3.45), dpi=220)
        symbol = r"\Psi" if f == "psi" else f
        ax.loglog(tau, values, "o-", color="#1f77b4", lw=1.65, markersize=4.7,
                  label=r"$%s$ error" % symbol)
        ax.loglog(tau, guide, "-", color="#ff7f0e", lw=1.65, label=r"$O(\tau^{%d})$" % slope)
        ax.set_title("k=%d" % k, pad=10)
        ax.set_xlabel(r"$\tau$")
        ax.set_ylabel("Error")
        ax.set_xlim(.95*tau[0], 1.06*tau[-1])
        ax.set_xticks(tau, [r["tau"] for r in ordered])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(True, which="major", color="#d7d7d7", linewidth=1., alpha=.6)
        ax.legend(frameon=False, loc="upper left")
        fig.tight_layout()
        fig.savefig(output / ("example51_k%d_%s.png" % (k, f)), bbox_inches="tight", facecolor="white")
        plt.close(fig)


def main(tables, output):
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "axes.labelsize": 13,
                         "axes.titlesize": 13, "xtick.labelsize": 11, "ytick.labelsize": 11,
                         "legend.fontsize": 11, "axes.unicode_minus": False, "mathtext.fontset": "dejavusans"})
    for k, rows in tables.items():
        plot(k, rows, output)
