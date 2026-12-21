"""
A global-sensitivity-analysis figure: a 3D cone ("corn"-spike) rendering
of each property's top-five Sobol total-order sensitivity indices (ST),
one cone per feature, laid out as a 2x2 grid (one property per panel) so
the per-property cone rows stay readable. Reads only the existing
sobol_sensitivity.csv table already written by 05_full_analysis_suite.py;
no model is refit.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import PROPERTY_COLOR, clean_label, PANEL_LABELS

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLES_DIR = f"{BASE_DIR}/tables"
FIG_DIR = f"{BASE_DIR}/figures"
os.makedirs(FIG_DIR, exist_ok=True)

PROPERTIES = ["dielectric_total", "refractive_index", "bandgap_hse06", "atomization_energy"]
PROP_TITLE = {p: clean_label(p) for p in PROPERTIES}
N_TOP = 5

sobol = pd.read_csv(f"{TABLES_DIR}/sobol_sensitivity.csv")
top = {p: sobol[sobol["property"] == p].sort_values("ST", ascending=False).head(N_TOP).reset_index(drop=True)
       for p in PROPERTIES}


def _cone(ax, x0, y0, z0, height, radius=0.34, n_theta=48, color="#4393c3", alpha=0.92, zorder=5):
    """One 3D cone: circular base at z0, apex at z0+height."""
    theta = np.linspace(0, 2 * np.pi, n_theta)
    xs = x0 + radius * np.cos(theta)
    ys = y0 + radius * np.sin(theta)
    apex = (x0, y0, z0 + height)
    side_faces = [[(xs[i], ys[i], z0), (xs[i + 1], ys[i + 1], z0), apex]
                  for i in range(n_theta - 1)]
    base_face = [(xs[i], ys[i], z0) for i in range(n_theta)]
    poly = Poly3DCollection(side_faces + [base_face], facecolor=color,
                             edgecolor="#333333", linewidths=0.2, alpha=alpha, zorder=zorder)
    ax.add_collection3d(poly)


fig = plt.figure(figsize=(13.5, 11.5))
for i, prop_name in enumerate(PROPERTIES):
    ax = fig.add_subplot(2, 2, i + 1, projection="3d")
    ax.computed_zorder = False
    color = PROPERTY_COLOR[prop_name]
    rows = top[prop_name]
    n = len(rows)

    xx, yy = np.meshgrid([-0.7, n - 0.3], [-0.6, 0.6])
    ax.plot_surface(xx, yy, np.zeros_like(xx), color="#dddddd", alpha=0.3, zorder=0)

    for xi, row in rows.iterrows():
        val = float(row["ST"])
        _cone(ax, xi, 0.0, 0.0, val, color=color)
        ax.text(xi, 0.0, val + 0.06 * rows["ST"].max(), f"{val:.3f}", ha="center", va="bottom",
                fontsize=8.5, zorder=10, fontweight="bold")

    ax.set_xlim(-0.7, n - 0.3)
    ax.set_ylim(-0.8, 0.8)
    ax.set_zlim(0.0, rows["ST"].max() * 1.25)
    ax.set_xticks(range(n))
    ax.set_xticklabels([clean_label(f) for f in rows["feature"]], fontsize=6.6, rotation=-55, ha="left")
    ax.tick_params(axis="x", pad=0)
    ax.set_yticks([])
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor("none")
    ax.set_zlabel("Sobol $S_T$", labelpad=6, fontsize=8.5)
    ax.tick_params(axis="z", labelsize=7)
    ax.set_title(PROP_TITLE[prop_name], fontsize=10.5, pad=-6)
    ax.text2D(0.98, 0.95, f"({PANEL_LABELS[i]})", transform=ax.transAxes, fontsize=11,
              fontweight="bold", ha="right", va="top")
    ax.view_init(elev=14, azim=-82)

fig.suptitle("Global sensitivity analysis: top-5 composition descriptors per property\n"
             "(Sobol total-order index, 3D cone height = $S_T$)", fontsize=12.5, y=0.99)
fig.subplots_adjust(hspace=0.45, wspace=0.05, top=0.90)
fig.savefig(f"{FIG_DIR}/fig31_sensitivity_sobol_cone.png", dpi=280, bbox_inches="tight")
plt.close(fig)
print("saved fig31_sensitivity_sobol_cone.png")
