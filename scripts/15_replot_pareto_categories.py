"""
Replots the cost/accuracy (Pareto) frontier with model-family colors and
markers plus a short legend, instead of a single generic color: a
cluttered one-entry-per-model legend is hard to read with sixteen series,
so models are grouped into five broad families (linear, kernel/instance-
based, tree ensembles, boosting, neural network). Reads only the
pareto_frontier_cost_accuracy.csv table already written by
05_full_analysis_suite.py; no model is refit.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import PALETTE, panel_tag, clean_label, PANEL_LABELS, grid_2x2

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLES_DIR = f"{BASE_DIR}/tables"
FIG_DIR = f"{BASE_DIR}/figures"
os.makedirs(FIG_DIR, exist_ok=True)

PROPERTIES = ["dielectric_total", "refractive_index", "bandgap_hse06", "atomization_energy"]
PROP_TITLE = {p: clean_label(p) for p in PROPERTIES}

MODEL_CATEGORY = {
    "RandomForest": "Tree/Ensemble", "ExtraTrees": "Tree/Ensemble",
    "GradientBoosting": "Boosting", "HistGradientBoosting": "Boosting",
    "XGBoost": "Boosting", "LightGBM": "Boosting",
    "KNN": "Kernel/Instance-based", "KernelRidge_RBF": "Kernel/Instance-based",
    "SVR_RBF": "Kernel/Instance-based", "GaussianProcess": "Kernel/Instance-based",
    "Ridge": "Linear", "Lasso": "Linear", "ElasticNet": "Linear",
    "BayesianRidge": "Linear", "SVR_Linear": "Linear",
    "MLP": "Neural network",
}
CATEGORY_COLORS = {
    "Linear": PALETTE["steel_cyan"],
    "Kernel/Instance-based": PALETTE["forest_teal"],
    "Tree/Ensemble": PALETTE["burnt_sienna"],
    "Boosting": PALETTE["terracotta_rose"],
    "Neural network": PALETTE["deep_indigo"],
}
CATEGORY_MARKERS = {
    "Linear": "o",
    "Kernel/Instance-based": "D",
    "Tree/Ensemble": "s",
    "Boosting": "^",
    "Neural network": "P",
}

pareto = pd.read_csv(f"{TABLES_DIR}/pareto_frontier_cost_accuracy.csv")

fig, axes = grid_2x2(figsize=(12.5, 10.5))
for i, prop_name in enumerate(PROPERTIES):
    ax = axes[i]
    sub = pareto[pareto["property"] == prop_name]
    for cat in sorted(set(MODEL_CATEGORY.values())):
        rows = sub[sub["model"].map(MODEL_CATEGORY) == cat]
        ax.scatter(rows["fit_time_s"], rows["MAE"], s=75, color=CATEGORY_COLORS[cat],
                   marker=CATEGORY_MARKERS[cat], edgecolors="#1a202c", linewidth=0.6,
                   label=cat, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("Fit time, seconds (log scale)")
    ax.set_ylabel("MAE")
    ax.set_title(PROP_TITLE[prop_name], fontsize=9.5)
    panel_tag(ax, PANEL_LABELS[i])

handles, labels = axes[0].get_legend_handles_labels()
fig.subplots_adjust(hspace=0.35, wspace=0.3, bottom=0.14)
fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9, frameon=False,
           bbox_to_anchor=(0.5, 0.01))
fig.savefig(f"{FIG_DIR}/fig15_pareto_frontier.png", dpi=280, bbox_inches="tight")
plt.close(fig)
print("saved fig15_pareto_frontier.png")
