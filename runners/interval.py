"""Example 5.2 on [0, 0.5]: save and evaluate every time polynomial."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "source/two_dimensional"
SOURCE = ROOT / "data/example52/fields"
NAMES = ("psi_re", "psi_im", "A", "E")
DT, STEPS, POINTS = 0.025, 20, 201
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
sys.path.insert(0, str(CODE / "Numerical_Tests"))
import run_revision_tests as original
import run_example52 as problem
from revision_diagnostics import current_fields, invariants
import ngsolve as ng
import numpy as np


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_mesh(path):
    previous = os.getcwd()
    try:
        os.chdir(str(path.parent))
        return ng.Mesh(path.name)
    finally:
        os.chdir(previous)


def initial_data():
    return dict(exact_u_re=problem.psi0_re, exact_u_im=problem.psi0_im,
                exact_a=problem.A0, exact_e=problem.E0, V_func=problem.V0)


def capture_class(directory):
    class CaptureIntervals(original.MSGaussConservative):
        def _extrapolate_to_step_end(self):
            step = getattr(self, "captured_steps", 0) + 1
            assert self.enforce_invariants and self._step_converged and self.k == 2
            components = self._get_gfu_components()
            nodes = self.lag_nodes / self.dt
            vandermonde = np.vander(nodes, N=self.k + 1, increasing=True)
            arrays = dict(t_left=np.array((step - 1) * self.dt), dt=np.array(self.dt),
                          k=np.array(self.k), space_order=np.array(self.order),
                          lagrange_nodes_s=nodes,
                          lambda1=components[4 * self.k].vec.FV().NumPy().copy(),
                          lambda2=components[4 * self.k + 1].vec.FV().NumPy().copy())
            # Export before advancing the left field, without changing the time step.
            for block, (name, left) in enumerate(zip(NAMES, current_fields(self))):
                values = np.vstack([left.vec.FV().NumPy().copy()] + [
                    components[block * self.k + j].vec.FV().NumPy().copy()
                    for j in range(self.k)])
                arrays[name + "_lagrange"] = values
                arrays[name + "_power_s"] = np.linalg.solve(vandermonde, values)
                np.testing.assert_allclose(vandermonde @ arrays[name + "_power_s"],
                                           values, rtol=2e-13, atol=2e-14)
            np.savez_compressed(str(directory / ("interval_{:04d}.npz".format(step))), **arrays)
            super()._extrapolate_to_step_end()
            self.captured_steps = step
    return CaptureIntervals


def run(output, smoke=False):
    output = Path(output)
    config = read_json(SOURCE / "configuration.json")
    options = SimpleNamespace(**config["options"])
    assert (options.order, options.k, options.dt, options.tol, options.maxiter, options.guess) == (
        1, [2], [DT], 1e-10, 100, "unconstrained")
    names = ("run_example52.py", "ms_solver_conservative.py", "newton_iteration.py",
             "run_revision_tests.py", "revision_diagnostics.py", "ngsolve37_compat.py")
    hashes = {"Numerical_Tests/" + name: sha256(CODE / "Numerical_Tests" / name) for name in names}
    hashes["Packages/gauss_quadrature/gauss_legendre.py"] = sha256(CODE / "Packages/gauss_quadrature/gauss_legendre.py")
    for name, value in hashes.items():
        if config["source_sha256"][name] != value:
            raise ValueError("Numerical source differs from the recorded 5.2 run: " + name)
    steps = 2 if smoke else STEPS
    options.T, options.snapshot_times, options.no_snapshots = steps * DT, None, True
    options.output = str(output)
    ng.SetNumThreads(options.threads)
    mesh_source = ROOT / "data/example52/long_time/mesh.vol" if smoke else SOURCE / "mesh.vol"
    mesh = load_mesh(mesh_source)
    assert mesh.ne == (138 if smoke else 1346)
    output.mkdir(parents=True, exist_ok=False)
    directory = output / "constrained_T05"
    metadata = dict(replay_options=vars(options), source_sha256=hashes,
        mesh_sha256=sha256(mesh_source), elements=mesh.ne, smoke_test=smoke,
        points_per_interval=POINTS, python=sys.version, ngsolve=ng.__version__, numpy=np.__version__,
        note="Unconstrained prediction retained. Full time polynomials are exported before each step-end update.")
    original.write_json(str(output / "configuration.json"), metadata)
    method_class = original.MSGaussConservative
    try:
        original.MSGaussConservative = capture_class(directory)
        summary, _ = original.run_one(mesh, initial_data(), False, options, 2, DT, True,
                                     str(directory), capture_snapshots=False)
    finally:
        original.MSGaussConservative = method_class
    if summary["status"] != "completed" or summary["completed_steps"] != steps:
        raise RuntimeError("Interval calculation did not complete: " + str(summary))
    shutil.copy2(str(mesh_source), str(directory / "mesh.vol"))
    postprocess(output)
    return 0


def postprocess(output):
    output = Path(output)
    config = read_json(output / "configuration.json")
    directory = output / "constrained_T05"
    summary = read_json(directory / "summary.json")
    steps = summary["completed_steps"]
    assert summary["status"] == "completed"
    assert sha256(directory / "mesh.vol") == config["mesh_sha256"]
    ng.SetNumThreads(config["replay_options"]["threads"])
    mesh = load_mesh(directory / "mesh.vol")
    method = original.MSGaussConservative(mesh=mesh, order=1, k=2, dt=DT, N_T=steps,
        enforce_invariants=True, newton_tol=1e-10, newton_maxiter=100, **initial_data())
    fields = tuple(ng.GridFunction(space) for space in
                   (method.fes_h1, method.fes_h1, method.fes_hc, method.fes_hc))
    current = read_csv(directory / "invariants.csv")
    history = {(int(row["step"]), float(row["fraction"])): row for row in current}
    records, previous_right = [], None
    max_continuity, max_history, max_quadrature_gap = 0.0, 0.0, 0.0
    for step in range(1, steps + 1):
        with np.load(str(directory / ("interval_{:04d}.npz".format(step))), allow_pickle=False) as archive:
            arrays = {key: archive[key].copy() for key in archive.files}
        assert all(np.isfinite(value).all() for value in arrays.values())
        if previous_right is not None:
            for name, right in zip(NAMES, previous_right):
                left = arrays[name + "_power_s"][0]
                max_continuity = max(max_continuity, float(np.max(np.abs(left - right))))
                np.testing.assert_allclose(left, right, rtol=0, atol=2e-11)
        for index, fraction in enumerate(np.linspace(0, 1, POINTS)):
            for name, field in zip(NAMES, fields):
                coefficients = arrays[name + "_power_s"]
                field.vec.FV().NumPy()[:] = coefficients[0] + fraction * (coefficients[1] + fraction * coefficients[2])
            mass, energy = invariants(fields, mesh, problem.V0(0), 12)
            if index in (50, 100, 150, 200):
                row = history[(step, float(fraction))]
                for key, value in (("mass", mass), ("energy", energy)):
                    error = abs(value - float(row[key]))
                    max_history = max(max_history, error)
                    assert error < 2e-11
                _, energy_check = invariants(fields, mesh, problem.V0(0), 16)
                max_quadrature_gap = max(max_quadrature_gap, abs(energy_check - energy))
            if step > 1 and index == 0:
                continue
            records.append(dict(time=float(arrays["t_left"] + fraction * arrays["dt"]),
                step=step, fraction=float(fraction), mass=mass, energy=energy,
                mass_defect=mass - summary["initial_mass"], energy_defect=energy - summary["initial_energy"],
                is_time_node=int(index in (0, POINTS - 1))))
        previous_right = [field.vec.FV().NumPy().copy() for field in fields]
    assert len(records) == steps * (POINTS - 1) + 1
    filename = "mass_energy_smoke.csv" if config.get("smoke_test") else "mass_energy_0_0p5.csv"
    write_csv(output / filename, records)
    report = dict(parameters=dict(Ns=8 if config.get("smoke_test") else 24,
        triangles=mesh.ne, p=1, k=2, dt=DT, T=steps * DT, constrained=True,
        newton_tolerance=1e-10, newton_maxiter=100, initial_guess="unconstrained"),
        points=len(records), initial_mass=summary["initial_mass"], initial_energy=summary["initial_energy"],
        maximum_field_continuity_error=max_continuity, maximum_polynomial_history_error=max_history,
        maximum_quadrature_gap_at_check_points=max_quadrature_gap,
        note="Spatial integration of saved time polynomials, not interpolation of scalar histories.")
    for name in ("mass", "energy"):
        report[name] = dict(minimum=min(row[name] for row in records), maximum=max(row[name] for row in records),
            max_interior_defect=max(abs(row[name + "_defect"]) for row in records if not row["is_time_node"]),
            max_node_defect=max(abs(row[name + "_defect"]) for row in records if row["is_time_node"]))
    original.write_json(str(output / "verification.json"), report)
    print("Saved %d values from %d time polynomials to %s" % (len(records), steps, output), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/52-interval")
    parser.add_argument("--postprocess", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if output == ROOT / "data" or ROOT / "data" in output.parents:
        parser.error("Archived data are read-only; use a run directory")
    postprocess(output) if args.postprocess else run(output)
