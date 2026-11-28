"""Diagnostics for reviewer-requested tests; no changes to the equations."""

import math

import numpy as np
from ngsolve import (
    BilinearForm, GridFunction, InnerProduct, Integrate, LinearForm,
    Projector, curl, dx, grad,
)

from gauss_quadrature.gauss_legendre import lagrange_basis


def current_fields(method):
    return method.ure_n, method.uim_n, method.A_n, method.E_n


def interval_fields(method, fraction):
    """Evaluate the computed P_k polynomial BEFORE advancing the old fields."""
    if not getattr(method, "_step_converged", False):
        raise RuntimeError("Interval sampling requires a converged, unadvanced step")
    if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError("The interval fraction must be between zero and one")
    weights = [float(lagrange_basis(j, method.lag_nodes, fraction * method.dt))
               for j in range(method.k + 1)]
    components = method._get_gfu_components()
    fields = []
    spaces = (method.fes_h1, method.fes_h1, method.fes_hc, method.fes_hc)
    for block, (old, space) in enumerate(zip(current_fields(method), spaces)):
        value = GridFunction(space)
        value.vec.data = weights[0] * old.vec
        for j in range(method.k):
            value.vec.data += weights[j + 1] * components[block * method.k + j].vec
        fields.append(value)
    return tuple(fields)


def invariants(fields, mesh, potential, integration_order):
    u, v, a, e = fields
    density = u * u + v * v
    kinetic = (
        InnerProduct(grad(u), grad(u)) + InnerProduct(grad(v), grad(v))
        + InnerProduct(a, a) * density
        + 2 * InnerProduct(a, u * grad(v) - v * grad(u))
    )
    energy = (0.5 * kinetic + potential * density
              + 0.5 * (InnerProduct(e, e) + curl(a) * curl(a)))
    values = (float(Integrate(density, mesh, order=integration_order)),
              float(Integrate(energy, mesh, order=integration_order)))
    if not all(math.isfinite(value) for value in values):
        raise FloatingPointError("Non-finite mass or energy diagnostic")
    return values


class GaussDiagnostic:
    """Discrete dual H1 norm of (E, grad q) - (rho, q).

    The Riesz matrix represents (grad u, grad q) + (u, q), so it is
    invertible also for periodic functions. Periodic mean subtraction is
    a separately reported diagnostic, not a modification of the model.
    """

    def __init__(self, method, periodic, integration_order):
        self.mesh = method.mesh
        self.space = method.fes_h1
        self.periodic = periodic
        self.order = integration_order
        if sum(self.space.FreeDofs()) == 0:
            raise ValueError("The Gauss test space has no free degrees of freedom")
        self.volume = float(Integrate(1, self.mesh, order=integration_order))
        self.project = Projector(self.space.FreeDofs(), True)
        u, q = self.space.TnT()
        self.q = q
        self.measure = dx(bonus_intorder=integration_order)
        self.riesz = BilinearForm(self.space, symmetric=True)
        self.riesz += (InnerProduct(grad(u), grad(q)) + u * q) * self.measure
        self.riesz.Assemble()
        self.inverse = self.riesz.mat.Inverse(self.space.FreeDofs())
        one = LinearForm(self.space)
        one += q * self.measure
        one.Assemble()
        self.constant_load = one.vec.CreateVector()
        self.constant_load.data = self.project * one.vec
        self.initial_residual = None

    def _norm(self, residual):
        representer = residual.CreateVector()
        representer.data = self.inverse * residual
        squared = float(np.dot(residual.FV().NumPy(), representer.FV().NumPy()))
        if not math.isfinite(squared) or squared < -1e-12:
            raise FloatingPointError("Invalid Gauss residual norm")
        return math.sqrt(max(0.0, squared))

    def evaluate(self, fields):
        u, v, _, e = fields
        density = u * u + v * v
        mean_density = float(Integrate(density, self.mesh, order=self.order)) / self.volume
        load = LinearForm(self.space)
        load += (InnerProduct(e, grad(self.q)) - density * self.q) * self.measure
        load.Assemble()
        residual = load.vec.CreateVector()
        residual.data = self.project * load.vec
        if self.initial_residual is None:
            self.initial_residual = residual.CreateVector()
            self.initial_residual.data = residual
        change = residual.CreateVector()
        change.data = residual - self.initial_residual
        result = {
            "gauss_dual_h1": self._norm(residual),
            "gauss_change_dual_h1": self._norm(change),
            "mean_density": mean_density,
            "gauss_mean_free_dual_h1": None,
            "periodic_constant_mode": None,
        }
        if self.periodic:
            mean_free = residual.CreateVector()
            mean_free.data = residual + mean_density * self.constant_load
            result["gauss_mean_free_dual_h1"] = self._norm(mean_free)
            result["periodic_constant_mode"] = -mean_density * self.volume
        return result


def field_errors(fields, reference, mesh, integration_order):
    differences = [a - b for a, b in zip(fields, reference)]
    densities = [differences[0] ** 2 + differences[1] ** 2,
                 InnerProduct(differences[2], differences[2]),
                 InnerProduct(differences[3], differences[3])]
    return {name: math.sqrt(max(0.0, float(Integrate(value, mesh, order=integration_order))))
            for name, value in zip(("error_psi", "error_A", "error_E"), densities)}
