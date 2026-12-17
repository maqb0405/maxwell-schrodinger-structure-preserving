"""Final-time L2 errors and adjacent-row rates, Eq. (5.2)."""
import hashlib
import json
from math import log

import numpy as np

from runners.spatial import Space

COUNTS = (100, 150, 200, 300)
FIELDS = ("psi", "A", "E")


def step_records(history):
    """Keep 'iterations' as the constrained count, as in the original history."""
    records = []
    for step in history:
        row = {k: v for k, v in step.items() if k not in ("prediction", "newton")}
        row["predictor_iterations"] = step["prediction"]["iterations"]
        row["total_iterations"] = row["predictor_iterations"] + row["iterations"]
        records.append(row)
    return records


def load_reference(directory, n):
    with np.load(directory / ("k4_N%d.npz" % n), allow_pickle=False) as z:
        info = json.loads(str(z["stats"]))
        if (info["k"], info["N"], info["T"], info["Ns"], info["elements"]) != (4, n, 1, 8, 138):
            raise ValueError("Wrong reference mesh, degree or final time")
        if z["constraints"].shape != (n, 2) or not np.all(z["constraints"][:, 1] <= 5e-17):
            raise ValueError("Invalid reference constraints")
        return dict(psi=z["end_z"], A=z["end_a"], E=z["end_e"])


def load_trial(folder, k, n, space, mesh_hash):
    path = folder / ("k%d_dt%.6g" % (k, 1/n)) / "final_fields.npz"
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["metadata"]))
        spec, history = meta["spec"], meta["history"]
        opts = spec["settings"]
        if not (spec["mesh_sha256"] == mesh_hash and spec["dt"] == 1/n and
                opts["k"] == k and opts["spatial_order"] == 1 and opts["enforce_invariants"]
                and opts["T"] == 1 and not opts["source_terms"] and len(history) == n
                and meta["summary"]["status"] == "completed" and abs(history[-1]["time"]-1) < 1e-12):
            raise ValueError("Wrong trial settings: " + str(path))
        for row in history:
            for phase in ("prediction", "newton"):
                solve = row[phase]
                if not (solve["converged"] and 0 <= solve["residual_norm"] <= 1e-10 and
                        0 <= solve["step_norm"] <= 1e-10):
                    raise ValueError("Newton check failed: " + str(path))
        return dict(psi=(z["psi_re"] + 1j*z["psi_im"])[space.fh],
                    A=z["A"][space.fc], E=z["E"][space.fc])


def l2(space, field, delta):
    # Check the FE mass-matrix norm against element quadrature.
    if field == "psi":
        mass = space.m
        density = abs(space.p @ delta)**2
    else:
        mass = space.mc
        density = abs(space.ax @ delta)**2 + abs(space.ay @ delta)**2
    result = np.sqrt(np.vdot(delta, mass @ delta).real)
    np.testing.assert_allclose(result, np.sqrt(space.w @ density), rtol=2e-12, atol=1e-27)
    return float(result)


def convergence(directory, degrees=(2, 3)):
    ref_dir = directory / "reference"
    space = Space(ref_dir / "spatial.npz")
    refs = [load_reference(ref_dir, n) for n in (800, 1600)]
    tables, changes = {}, []
    for k in degrees:
        folder = directory / ("k%d" % k)
        mesh_hash = hashlib.sha256((folder / "mesh.vol").read_bytes()).hexdigest()
        if mesh_hash != "2c672cb9eed3aef1f15df313372a2469af3258f47084344c89ab1cc5fe14d3dd":
            raise ValueError("Unexpected Example 5.1 mesh")
        tables[k], previous = [], {}
        for i, n in enumerate(COUNTS):
            trial = load_trial(folder, k, n, space, mesh_hash)
            row = {"tau": "1/%d" % n}
            for name in FIELDS:
                errors = [l2(space, name, trial[name] - ref[name]) for ref in refs]
                row["err_" + name] = errors[0]
                row["rate_" + name] = ""
                if i:
                    rates = [log(old/new)/log(n/COUNTS[i-1])
                             for old, new in zip(previous[name], errors)]
                    row["rate_" + name] = rates[0]
                    changes.append(abs(rates[0] - rates[1]))
                previous[name] = errors
            tables[k].append(row)
    return tables, max(changes)
