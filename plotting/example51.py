"""Reproduce the six Example 5.1 panels from the saved unforced studies."""

import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter, NullLocator


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "data/example51"
OUTPUT = ROOT / "figures/example51"
TABLE_STEPS = (1.0 / 100, 1.0 / 150, 1.0 / 200)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    records = {}
    for k in (2, 3):
        source = SOURCES / "k{}".format(k)
        result = read_json(source / "results.json")
        config = read_json(source / "configuration.json")
        settings = config["settings"]
        assert result["completed_runs"] == result["expected_runs"] == 7
        assert settings["k"] == k and settings["T"] == 1 and settings["N_s"] == 8
        assert settings["spatial_order"] == 1 and settings["enforce_invariants"]
        assert settings["source_terms"] is False and settings["exact_solution"] is None
        assert settings["time_steps"] == [1.0 / n for n in (100, 150, 200, 300, 400, 600, 800)]
        assert all(run["status"] == "completed" for run in result["runs"])
        differences = {row["coarse_dt"]: row for row in result["differences"]}
        orders = {row["dt1"]: row for row in result["orders"]}
        assert len(differences) == 5
        assert all(math.isclose(row["coarse_dt"], 2 * row["fine_dt"])
                   for row in differences.values())
        provenance = [dict(source=str(source.relative_to(ROOT)),
            results_sha256=hashlib.sha256((source / "results.json").read_bytes()).hexdigest())]
        assert set(orders) == set(TABLE_STEPS)
        for row in orders.values():
            a, b, c = row["dt1"], row["dt2"], row["dt3"]
            assert math.isclose(a / b, 2.0) and math.isclose(b / c, 2.0)
            for field in ("psi", "A", "E"):
                measured_ratio = differences[a]["difference_" + field] / differences[b]["difference_" + field]
                assert math.isclose(math.log2(measured_ratio), row["rate_" + field], abs_tol=1e-10)
        records[k] = dict(sources=provenance, configuration=config,
                          differences=[differences[tau] for tau in TABLE_STEPS],
                          orders=[orders[tau] for tau in TABLE_STEPS],
                          all_differences=sorted(differences.values(), key=lambda row: -row["coarse_dt"]),
                          normalization="none; raw L2 differences between tau and tau/2",
                          plotted={})
    assert records[2]["configuration"]["mesh_sha256"] == records[3]["configuration"]["mesh_sha256"]
    for key, value in records[2]["configuration"]["settings"].items():
        if key != "k":
            assert value == records[3]["configuration"]["settings"][key]

    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11,
                         "axes.labelsize": 13, "axes.titlesize": 13,
                         "xtick.labelsize": 11, "ytick.labelsize": 11,
                         "legend.fontsize": 11, "axes.unicode_minus": False,
                         "mathtext.fontset": "dejavusans"})
    for k, record in records.items():
        rows = sorted(record["differences"], key=lambda row: row["coarse_dt"])
        tau = np.array([row["coarse_dt"] for row in rows])
        fine_tau = np.array([row["fine_dt"] for row in rows])
        for field in ("A", "E", "psi"):
            values = np.array([row["difference_" + field] for row in rows])
            assert np.isfinite(values).all() and np.all(values > 0)
            # Keep the theoretical slope fixed; only its vertical position changes.
            guide_tau = tau
            guide_scale = 1.8 * np.max(values / tau ** (2 * k))
            guide = guide_scale * guide_tau ** (2 * k)
            record["plotted"][field] = dict(tau=tau.tolist(), fine_tau=fine_tau.tolist(),
                raw_difference=values.tolist(), guide_exponent=2 * k,
                guide_scale=float(guide_scale))
            symbol = r"\Psi" if field == "psi" else field
            fig, ax = plt.subplots(figsize=(4.25, 3.45), dpi=220)
            ax.loglog(tau, values, "o-", color="#1f77b4", lw=1.65,
                      markersize=4.7, label=r"$%s$ difference" % symbol)
            ax.loglog(guide_tau, guide, "-", color="#ff7f0e", lw=1.65,
                      label=r"$O(\tau^{%d})$" % (2 * k))
            ax.set_title("k={}".format(k), pad=10)
            ax.set_xlabel(r"$\tau$")
            ax.set_ylabel("Difference")
            ax.set_xlim(0.95 * tau[0], 1.06 * tau[-1])
            ax.set_xticks(tau)
            ax.set_xticklabels(["1/{}".format(round(1.0 / value)) for value in tau])
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.grid(True, which="major", color="#d7d7d7", linewidth=1.0, alpha=0.6)
            ax.legend(frameon=False, loc="upper left")
            fig.tight_layout()
            target = OUTPUT / "self_convergence_k{}_{}.png".format(k, field)
            fig.savefig(str(target), bbox_inches="tight", facecolor="white")
            plt.close(fig)
            print(target)
    (OUTPUT / "self_convergence_data.json").write_text(
        json.dumps(records, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
