"""Plot the saved Example 5.3 section and tetrahedral mesh without a PDE solve."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/example53/on/mesh.vol"
SECTION = ROOT / "data/example53/mesh_section"
DEFAULT_OUTPUT = ROOT / "figures/example53"
TET_EDGES = np.array(((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)))


def load_geometry():
    old_info = json.loads((SECTION / "mesh_section_info.json").read_text())
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    if digest != old_info["source_mesh_sha256"]:
        raise ValueError("The saved section and three-dimensional mesh differ.")
    with np.load(SECTION / "section_geometry.npz") as data:
        section_edges = data["segments"].copy()
    with np.load(SECTION / "mesh_geometry.npz", allow_pickle=False) as data:
        vertices = data["vertices"].copy()
        tetrahedra = data["tetrahedra"].copy()
        if str(data["mesh_sha256"]) != digest:
            raise ValueError("The three-dimensional geometry belongs to a different mesh.")
    if tetrahedra.shape != (24433, 4) or len(vertices) != 4426:
        raise ValueError("Unexpected Example 5.3 mesh dimensions.")
    edge_ids = np.unique(np.sort(tetrahedra[:, TET_EDGES].reshape(-1, 2), axis=1),
                         axis=0)
    points = vertices[tetrahedra]
    volumes = np.abs(np.linalg.det(points[:, 1:] - points[:, :1])) / 6.0
    if np.any(volumes <= 0) or not np.isclose(volumes.sum(), 1000.0):
        raise ValueError("The tetrahedra do not form the expected box volume.")
    info = {
        "source_mesh": str(SOURCE),
        "source_mesh_sha256": digest,
        "elements_3d": int(len(tetrahedra)),
        "vertices_3d": int(len(vertices)),
        "unique_tetrahedral_edges": int(len(edge_ids)),
        "section_edges": int(len(section_edges)),
        "domain_lower": vertices.min(axis=0).tolist(),
        "domain_upper": vertices.max(axis=0).tolist(),
        "tetrahedral_volume_sum": float(volumes.sum()),
        "section_geometry_reused": True,
        "mesh_regenerated": False,
        "pde_solved": False,
        "three_dimensional_view": "All unique edges of the saved tetrahedra.",
    }
    return section_edges, vertices[edge_ids], info


def plot_mesh(section_edges, edges_3d, output):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.linewidth": 0.7,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
    })
    fig = plt.figure(figsize=(9.4, 4.7))
    grid = fig.add_gridspec(1, 2, width_ratios=(1.15, 1))
    mesh_ax = fig.add_subplot(grid[0, 0], projection="3d")
    section_ax = fig.add_subplot(grid[0, 1])
    section_ax.add_collection(LineCollection(section_edges, colors="#242424",
                                             linewidths=0.38, antialiased=True))
    section_ax.set(xlim=(-5, 5), ylim=(-5, 5), xlabel=r"$x_1$", ylabel=r"$x_2$")
    section_ax.set_aspect("equal", adjustable="box")
    ticks = [-5, -2.5, 0, 2.5, 5]
    section_ax.set_xticks(ticks, ["{:g}".format(value) for value in ticks])
    section_ax.set_yticks(ticks, ["{:g}".format(value) for value in ticks])
    section_ax.tick_params(direction="out", length=3, width=0.7)

    mesh_ax.add_collection3d(Line3DCollection(edges_3d, colors="#242424",
                                             linewidths=0.16, alpha=0.22,
                                             clip_on=False))
    corners = np.array([(x, y, z) for x in (-5, 5)
                        for y in (-5, 5) for z in (-5, 5)])
    outline = np.array([[a, b] for i, a in enumerate(corners)
                        for b in corners[i + 1:] if np.count_nonzero(a != b) == 1])
    mesh_ax.add_collection3d(Line3DCollection(outline, colors="#424242",
                                             linewidths=0.55, alpha=0.65,
                                             clip_on=False))
    mesh_ax.set(xlim=(-5, 5), ylim=(-5, 5), zlim=(-5, 5),
                xlabel=r"$x_1$", ylabel=r"$x_2$")
    mesh_ax.set_proj_type("ortho")
    try:
        mesh_ax.set_box_aspect((1, 1, 1), zoom=1.13)
    except TypeError:
        mesh_ax.set_box_aspect((1, 1, 1))
        mesh_ax.dist = 10 / 1.13
    mesh_ax.view_init(elev=24, azim=-58)
    mesh_ax.grid(False)
    for axis in (mesh_ax.xaxis, mesh_ax.yaxis, mesh_ax.zaxis):
        axis.set_ticks([-5, 0, 5])
        axis.set_tick_params(labelsize=10, pad=0)
        axis.labelpad = 1
        axis.pane.fill = False
        axis.pane.set_edgecolor("white")

    fig.subplots_adjust(left=0.01, right=0.985, bottom=0.14,
                        top=0.90, wspace=0.28)
    mesh_ax.text2D(1.09, 0.55, r"$x_3$", transform=mesh_ax.transAxes,
                   ha="left", va="center", fontsize=12)
    for ax, title in ((mesh_ax, "(a) Three-dimensional mesh"),
                      (section_ax, r"(b) Full section, $x_3=0$")):
        position = ax.get_position()
        fig.text(position.x0 + position.width / 2, 0.94, title,
                 ha="center", va="center", fontsize=11)
    for suffix in ("png", "pdf"):
        fig.savefig(output / ("example53_mesh_section." + suffix), dpi=300,
                    bbox_inches="tight", facecolor="white", pad_inches=0.06)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    section_edges, edges_3d, info = load_geometry()
    plot_mesh(section_edges, edges_3d, args.output)
    (args.output / "mesh_figure_info.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))
    print("Figure: " + str(args.output / "example53_mesh_section.png"))


if __name__ == "__main__":
    main()
