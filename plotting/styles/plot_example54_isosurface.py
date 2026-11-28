"""Plot the |psi|=0.10 isosurfaces for Example 5.4."""

import csv
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes


ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "example54_outputs")
OUT_PATH = os.path.join(DATA_DIR, "example54_isosurfaces.png")
ISO_LEVEL = 0.10
SIGMA = 1.0
L = 5.0
SNAPSHOTS = [
    ("0", "psi_sq_snapshot_t_0p00.csv"),
    ("0.3", "psi_sq_snapshot_t_0p30.csv"),
    ("0.7", "psi_sq_snapshot_t_0p70.csv"),
    ("1", "psi_sq_snapshot_t_1p00.csv"),
]
PANEL_COLORS = ["#0F7C90", "#10B981", "#9ED80E", "#D6A323"]


def load_grid(csv_path):
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                (
                    float(row["x"]),
                    float(row["y"]),
                    float(row["z"]),
                    float(row["psi_sq"]),
                )
            )
    arr = np.array(rows, dtype=float)
    xs = np.unique(arr[:, 0])
    ys = np.unique(arr[:, 1])
    zs = np.unique(arr[:, 2])
    nx, ny, nz = len(xs), len(ys), len(zs)
    psi_abs = np.sqrt(np.maximum(arr[:, 3].reshape((nx, ny, nz)), 0.0))
    return xs, ys, zs, psi_abs


def shaded_facecolors(verts, faces, base_color):
    tris = verts[faces]
    v1 = tris[:, 1] - tris[:, 0]
    v2 = tris[:, 2] - tris[:, 0]
    normals = np.cross(v1, v2)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    lens[lens == 0.0] = 1.0
    normals = normals / lens
    light = np.array([-0.45, -0.25, 0.86], dtype=float)
    light = light / np.linalg.norm(light)
    intensity = np.clip(0.25 + 0.75 * (normals @ light), 0.0, 1.0)
    base = np.array(to_rgb(base_color), dtype=float)
    colors = np.empty((faces.shape[0], 4), dtype=float)
    colors[:, :3] = np.clip(base[None, :] * (0.55 + 0.55 * intensity[:, None]), 0.0, 1.0)
    colors[:, 3] = 0.98
    return colors


def style_axis(ax):
    ax.set_xlim(-L, L)
    ax.set_ylim(-L, L)
    ax.set_zlim(-L, L)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("X", labelpad=-2, fontsize=11)
    ax.set_ylabel("Y", labelpad=-2, fontsize=11)
    ax.set_zlabel("Z", labelpad=-2, fontsize=11)
    ticks = [-3, -1, 1, 3, 5]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_zticks(ticks)
    ax.tick_params(pad=-1, labelsize=8)
    ax.view_init(elev=18, azim=62)
    ax.invert_xaxis()
    ax.invert_zaxis()
    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        axis.pane.fill = False
        axis.pane.set_edgecolor("#cccccc")
    ax.grid(True, color="#d8d8d8", linewidth=0.5, alpha=0.75)


def main():
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm"})
    fig = plt.figure(figsize=(10.4, 10.2), facecolor="white")

    for idx, ((tlabel, filename), color) in enumerate(zip(SNAPSHOTS, PANEL_COLORS)):
        xs, ys, zs, psi_abs = load_grid(os.path.join(DATA_DIR, filename))
        dx = float(xs[1] - xs[0])
        dy = float(ys[1] - ys[0])
        dz = float(zs[1] - zs[0])
        smooth = gaussian_filter(psi_abs, sigma=SIGMA, mode="nearest")

        ax = fig.add_subplot(2, 2, idx + 1, projection="3d")
        if np.max(smooth) > ISO_LEVEL:
            verts, faces, _, _ = marching_cubes(smooth, level=ISO_LEVEL, spacing=(dx, dy, dz))
            verts[:, 0] += xs[0]
            verts[:, 1] += ys[0]
            verts[:, 2] += zs[0]
            facecolors = shaded_facecolors(verts, faces, color)
            surf = ax.plot_trisurf(
                verts[:, 0],
                verts[:, 1],
                verts[:, 2],
                triangles=faces,
                linewidth=0.0,
                antialiased=True,
                shade=False,
            )
            surf.set_facecolors(facecolors)
            surf.set_edgecolor((0, 0, 0, 0.06))
        style_axis(ax)
        ax.text2D(
            0.20,
            -0.10,
            f"({chr(97 + idx)})  $|\\psi|$ at t={tlabel}",
            transform=ax.transAxes,
            fontsize=16,
        )

    fig.subplots_adjust(left=0.04, right=0.98, bottom=0.05, top=0.98, wspace=0.10, hspace=0.20)
    fig.savefig(OUT_PATH, dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(OUT_PATH)


if __name__ == "__main__":
    main()
