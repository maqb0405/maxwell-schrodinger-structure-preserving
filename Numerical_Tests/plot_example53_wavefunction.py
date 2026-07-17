"""Plot real and imaginary wave-function slices for Example 5.3."""

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize
import numpy as np


ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "example53_outputs")
SNAPSHOT_TIMES = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]


def read_slice(path):
    xs, ys = [], []
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            px = float(row["x"])
            py = float(row["y"])
            re_val = float(row["psi_re"])
            im_val = float(row["psi_im"])
            xs.append(px)
            ys.append(py)
            rows.append((px, py, re_val, im_val))

    xuniq = sorted(set(xs))
    yuniq = sorted(set(ys))
    re_grid = np.zeros((len(yuniq), len(xuniq)))
    im_grid = np.zeros((len(yuniq), len(xuniq)))
    x_index = {v: i for i, v in enumerate(xuniq)}
    y_index = {v: j for j, v in enumerate(yuniq)}
    for px, py, re_val, im_val in rows:
        re_grid[y_index[py], x_index[px]] = re_val
        im_grid[y_index[py], x_index[px]] = im_val

    X, Y = np.meshgrid(xuniq, yuniq)
    return X, Y, re_grid, im_grid


def save_montage(path, field_name):
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "axes.unicode_minus": False,
        }
    )

    datasets = []
    zmin = None
    zmax = None
    for tval in SNAPSHOT_TIMES:
        tag = f"{tval:.1f}".replace(".", "p")
        X, Y, re_grid, im_grid = read_slice(os.path.join(DATA_DIR, f"slice_z0_t_{tag}.csv"))
        Z = re_grid if field_name == "re" else im_grid
        datasets.append((tval, X, Y, Z))
        cur_min = float(np.min(Z))
        cur_max = float(np.max(Z))
        zmin = cur_min if zmin is None else min(zmin, cur_min)
        zmax = cur_max if zmax is None else max(zmax, cur_max)

    bound = max(abs(zmin), abs(zmax), 1.0e-14)
    norm = Normalize(vmin=-bound, vmax=bound)
    fig = plt.figure(figsize=(17, 8), dpi=180)
    for idx, (tval, X, Y, Z) in enumerate(datasets, start=1):
        ax = fig.add_subplot(2, 4, idx, projection="3d")
        prefix = "Re" if field_name == "re" else "Im"
        ax.plot_surface(
            X,
            Y,
            Z,
            cmap="jet",
            norm=norm,
            linewidth=0,
            antialiased=True,
            rcount=min(120, Z.shape[0]),
            ccount=min(120, Z.shape[1]),
        )
        ax.set_title(rf"{prefix}($\psi$) on $z=0$ at $t={tval:g}$", fontsize=9)
        ax.set_xlabel("x/a.u.", fontsize=8, labelpad=2)
        ax.set_ylabel("y/a.u.", fontsize=8, labelpad=2)
        ax.set_zlabel(r"$\psi$", fontsize=8, labelpad=2)
        ax.tick_params(labelsize=7, pad=0)
        ax.view_init(elev=38, azim=-135)
        ax.set_box_aspect((1, 1, 1))
        ax.set_zlim(-bound, bound)

    sm = cm.ScalarMappable(norm=norm, cmap="jet")
    sm.set_array([])
    cax = fig.add_axes([0.92, 0.12, 0.015, 0.76])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.ax.tick_params(labelsize=8)
    fig.subplots_adjust(left=0.03, right=0.90, bottom=0.06, top=0.95, wspace=0.08, hspace=0.16)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    re_path = os.path.join(DATA_DIR, "example53_psi_re.png")
    im_path = os.path.join(DATA_DIR, "example53_psi_im.png")
    save_montage(re_path, "re")
    save_montage(im_path, "im")
    print(re_path)
    print(im_path)


if __name__ == "__main__":
    main()
