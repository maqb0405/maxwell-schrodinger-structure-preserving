"""
Helper for building periodic box meshes with local refinement near the origin.

Idea:
- keep a relatively coarse global maxh
- impose smaller local h values only on a cloud of points near the origin
- this gives a much denser mesh close to the singular potential while keeping
  the far field coarse

This does NOT guarantee exactly the same number of elements as a uniform mesh,
but it is the practical way to get "origin refined, far field coarse" meshes
under Netgen/NGSolve in the current project.
"""

import math
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from ngsolve37_compat import bootstrap_ngsolve37

bootstrap_ngsolve37()

from ngsolve import Mesh
from netgen.csg import CSGeometry, OrthoBrick, Plane, Pnt, Vec
from netgen.meshing import Pnt as MeshPnt


def _make_periodic_box_geometry(half_width):
    geo = CSGeometry()
    left = Plane(Pnt(-half_width, 0, 0), Vec(-1, 0, 0))
    right = Plane(Pnt(half_width, 0, 0), Vec(1, 0, 0))
    back = Plane(Pnt(0, -half_width, 0), Vec(0, -1, 0))
    front = Plane(Pnt(0, half_width, 0), Vec(0, 1, 0))
    bottom = Plane(Pnt(0, 0, -half_width), Vec(0, 0, -1))
    top = Plane(Pnt(0, 0, half_width), Vec(0, 0, 1))
    brick = OrthoBrick(
        Pnt(-half_width - 1, -half_width - 1, -half_width - 1),
        Pnt(half_width + 1, half_width + 1, half_width + 1),
    ).bc("outer")
    cube = brick * left * right * back * front * bottom * top
    geo.Add(cube)
    geo.PeriodicSurfaces(left, right)
    geo.PeriodicSurfaces(back, front)
    geo.PeriodicSurfaces(bottom, top)
    return geo


def _cartesian_cloud(radius, spacing):
    pts = []
    n = int(math.ceil(radius / spacing))
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            for k in range(-n, n + 1):
                px = i * spacing
                py = j * spacing
                pz = k * spacing
                if px * px + py * py + pz * pz <= radius * radius + 1e-14:
                    pts.append((px, py, pz))
    return pts


def make_periodic_mesh_localref(
    half_width=5.0,
    global_maxh=1.8,
    local_levels=None,
):
    """
    Build a periodic mesh with optional local refinement balls around the origin.

    Parameters
    ----------
    half_width:
        Domain is [-half_width, half_width]^3
    global_maxh:
        Coarse far-field mesh size
    local_levels:
        list of tuples (radius, hloc, spacing)
        Example:
            [
                (1.0, 0.35, 0.25),
                (0.5, 0.20, 0.12),
            ]
        This means:
        - within a cloud of points filling radius 1.0, try to enforce h <= 0.35
        - within a denser cloud near radius 0.5, try to enforce h <= 0.20
    """
    if local_levels is None:
        local_levels = [
            (1.2, 0.45, 0.35),
            (0.7, 0.28, 0.20),
            (0.35, 0.18, 0.10),
        ]

    geo = _make_periodic_box_geometry(half_width)

    for radius, hloc, spacing in local_levels:
        for px, py, pz in _cartesian_cloud(radius, spacing):
            geo.RestrictH(MeshPnt(px, py, pz), hloc)

    return Mesh(geo.GenerateMesh(maxh=global_maxh))


if __name__ == "__main__":
    mesh = make_periodic_mesh_localref(
        half_width=5.0,
        global_maxh=1.8,
        local_levels=[
            (1.2, 0.45, 0.35),
            (0.7, 0.28, 0.20),
            (0.35, 0.18, 0.10),
        ],
    )
    print(f"local-refined periodic mesh elements = {mesh.ne}")
