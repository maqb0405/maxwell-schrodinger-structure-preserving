"""Mass, energy and field evaluation for the two-dimensional examples."""

import math
from ngsolve import GridFunction, InnerProduct, Integrate, curl, grad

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
