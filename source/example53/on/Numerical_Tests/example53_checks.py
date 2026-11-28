"""Check periodic identifications and finite-element traces without advancing time."""
import numpy as np
from ngsolve import BND, GridFunction
from ngsolve.fem import NODE_TYPE


def face_points(mesh, half_width):
    result = []
    # Interior points avoid the ambiguous surface-normal trace at triangle edges.
    for face in mesh.Elements(BND):
        vertices = np.array([mesh.vertices[v.nr].point for v in face.vertices])
        if len(vertices) != 3:
            raise ValueError("The saved mesh must have triangular boundary faces")
        for normal in range(3):
            if np.max(np.abs(vertices[:, normal] + half_width)) > 1e-8:
                continue
            left = np.array((0.231, 0.337, 0.432)) @ vertices
            left[normal] = -half_width
            right = left.copy()
            right[normal] = half_width
            tangent = [j for j in range(3) if j != normal]
            result.append((normal, tangent, mesh(*left), mesh(*right)))
    if {entry[0] for entry in result} != {0, 1, 2}:
        raise ValueError("Could not sample all three periodic boundary directions")
    return result


def traces(fields, points):
    jumps = {name: [0.0] * 3 for name in ("psi_re", "psi_im", "A_tangent", "E_tangent")}
    for normal, tangent, left, right in points:
        for name, field in zip(("psi_re", "psi_im"), fields[:2]):
            jumps[name][normal] = max(jumps[name][normal], abs(float(field(left)) - float(field(right))))
        for name, field in zip(("A_tangent", "E_tangent"), fields[2:]):
            delta = np.asarray(field(left)) - np.asarray(field(right))
            jumps[name][normal] = max(jumps[name][normal], float(np.max(np.abs(delta[tangent]))))
    values = [v for group in jumps.values() for v in group]
    if not np.isfinite(values).all() or max(values) > 1e-8:
        raise ValueError("Periodic trace check failed: " + str(jumps))
    return jumps


def verify_periodic(mesh, method, half_width):
    groups = {}
    for (master, slave), group in mesh.GetPeriodicNodePairs(NODE_TYPE.VERTEX):
        delta = np.asarray(mesh.vertices[slave].point) - np.asarray(mesh.vertices[master].point)
        axes = np.flatnonzero(np.abs(delta) > 1e-8)
        if len(axes) != 1 or not np.isclose(abs(delta[axes[0]]), 2 * half_width):
            raise ValueError("Incorrect periodic vertex translation")
        record = groups.setdefault(str(group), dict(axis=int(axes[0]), vertex_pairs=0))
        if record["axis"] != axes[0]:
            raise ValueError("Mixed axes in a periodic identification")
        record["vertex_pairs"] += 1
    if len(groups) != 3 or {g["axis"] for g in groups.values()} != {0, 1, 2}:
        raise ValueError("Three periodic identification groups are required")
    spaces = dict(H1_total=method.fes_h1.ndof, H1_free=sum(method.fes_h1.FreeDofs()),
                  HCurl_total=method.fes_hc.ndof, HCurl_free=sum(method.fes_hc.FreeDofs()))
    if spaces["H1_free"] >= spaces["H1_total"] or spaces["HCurl_free"] >= spaces["HCurl_total"]:
        raise ValueError("Periodic finite-element spaces were not identified")
    points = face_points(mesh, half_width)
    random_fields = [GridFunction(space) for space in
                     (method.fes_h1, method.fes_h1, method.fes_hc, method.fes_hc)]
    rng = np.random.RandomState(532025)
    for field in random_fields:
        free = np.array(list(field.space.FreeDofs()), dtype=bool)
        field.vec.FV().NumPy()[free] = rng.normal(size=int(free.sum()))
    return dict(groups=groups, spaces=spaces, face_pairs_checked=len(points),
                random_field_jumps=traces(random_fields, points)), points
