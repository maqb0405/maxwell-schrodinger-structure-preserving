"""Corrected Example 5.4 with an unconstrained guess for each constrained step."""

import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.append(ROOT)
PACKAGES = os.path.join(os.path.dirname(ROOT), "Packages")
if PACKAGES not in sys.path:
    sys.path.append(PACKAGES)

from ngsolve37_compat import bootstrap_ngsolve37
bootstrap_ngsolve37()
from ngsolve import CF, InnerProduct, Integrate, Mesh, cos, curl, exp, grad, sin, x, y, z
from netgen.csg import CSGeometry, OrthoBrick, Pnt
from ms_solver_conservative import MSGaussConservative

L = 5.0
SHIFT = 2.0
KAPPA = 1.0e-2
T = 1.5
DT = 0.1
ORDER = 1
K = 1
MAXH = 0.5
SAMPLE_COUNT = 26
SNAPSHOT_STEPS = {0: 0.0, 3: 0.3, 7: 0.7, 10: 1.0}

with open(os.path.join(ROOT, "run_settings.json"), encoding="utf-8") as stream:
    SETTINGS = json.load(stream)
if set(SETTINGS) != {"enforce_invariants"} or type(SETTINGS["enforce_invariants"]) is not bool:
    raise ValueError("run_settings.json must contain one boolean: enforce_invariants")
ENFORCE_INVARIANTS = SETTINGS["enforce_invariants"]
if not ENFORCE_INVARIANTS:
    raise ValueError("This package requires the constrained corrector to be enabled")
OUTPUT_DIR = os.path.join(ROOT, "example54_k1_predictor_outputs")


def make_mesh(half_width, maxh):
    geo = CSGeometry()
    geo.Add(OrthoBrick(Pnt(-half_width, -half_width, -half_width),
                      Pnt(half_width, half_width, half_width)).bc("outer"))
    return Mesh(geo.GenerateMesh(maxh=maxh))


def amplitude():
    return exp(-(x + SHIFT) * (x + SHIFT) - y * y - z * z) + exp(
        -(x - SHIFT) * (x - SHIFT) - y * y - z * z)


def phase():
    return KAPPA * (x * x + y + z)


def psi0_re(t):
    return amplitude() * cos(phase())


def psi0_im(t):
    return amplitude() * sin(phase())


def A0(t):
    return CF((exp((x * x - 25.0) * y * y * z * z),
               exp(x * x * (y * y - 25.0) * z * z),
               exp(x * x * y * y * (z * z - 25.0))))


def zero_vec(t):
    return CF((0, 0, 0))


def zero_scalar(t):
    return CF(0)


def compute_mass(solver):
    return float(Integrate(solver.ure_n * solver.ure_n + solver.uim_n * solver.uim_n,
                           solver.mesh, order=2 * solver.order + 4))


def compute_energy(solver):
    psi_sq = solver.ure_n * solver.ure_n + solver.uim_n * solver.uim_n
    grad_part = InnerProduct(grad(solver.ure_n), grad(solver.ure_n)) + InnerProduct(
        grad(solver.uim_n), grad(solver.uim_n))
    A_sq = InnerProduct(solver.A_n, solver.A_n)
    coupling = 2.0 * InnerProduct(solver.A_n,
        solver.ure_n * grad(solver.uim_n) - solver.uim_n * grad(solver.ure_n))
    field_part = InnerProduct(solver.E_n, solver.E_n) + curl(solver.A_n) * curl(solver.A_n)
    total = 0.5 * (grad_part + A_sq * psi_sq + coupling) + 0.5 * field_part
    return float(Integrate(total, solver.mesh, order=2 * solver.order + 4))


def get_lagrange_multipliers(solver):
    if not solver.enforce_invariants:
        return 0.0, 0.0
    comp = solver._get_gfu_components()
    return (float(comp[4 * solver.k].vec.FV().NumPy()[0]),
            float(comp[4 * solver.k + 1].vec.FV().NumPy()[0]))


def save_snapshot_csv(path, coords, values):
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["x", "y", "z", "psi_sq"])
        for (px, py, pz), value in zip(coords, values):
            writer.writerow([px, py, pz, value])


if __name__ == "__main__":
    from example54_runtime import run
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    sys.exit(run(sys.modules[__name__]))
