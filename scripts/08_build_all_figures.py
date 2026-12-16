"""
Full expanded figure set: a study design schematic, model benchmark
bars, parity plots, leave-one-X-out splits, Sobol sensitivity, SHAP
beeswarm plots, attribution agreement, feature-group ablation,
calibration/uncertainty-quantification plots, the Pareto frontier,
learning curves, noise-injection robustness, bias-variance plots,
PCA/t-SNE/UMAP representation plots, a Williams plot, the multi-task and
influence-cleaning comparisons, a Taylor diagram, per-source bias
calibration, dataset composition, and worst-residual highlighting.
Every figure has at most 4 subpanels and uses the fixed qualitative
palette and underscore-free labels from plot_style.py. This script only
plots already-saved results; it does not train any models, so it runs
quickly even on a laptop.
"""
import sys
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import umap

warnings.filterwarnings("ignore")

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import PALETTE, SEQUENCE, PROPERTY_COLOR, REFERENCE_GRAY, panel_tag, clean_label, PANEL_LABELS, model_style_map, TEAL_ROSE, grid_2x2, grid_triangle, grid_2x2_polar
from common_protocols import get_feature_columns

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = f"{BASE_DIR}/data"
TABLES_DIR = f"{BASE_DIR}/tables"
FIG_DIR = f"{BASE_DIR}/figures"
os.makedirs(FIG_DIR, exist_ok=True)

PROPERTIES = ["dielectric_total", "refractive_index", "bandgap_hse06", "atomization_energy"]
PROP_TITLE = {p: clean_label(p) for p in PROPERTIES}
EXTERNAL_PROPS = ["dielectric_total", "refractive_index", "bandgap_hse06"]
EXTERNAL_NAME = {"dielectric_total": "ACS Materials Au 2024", "refractive_index": "Molecules 2020", "bandgap_hse06": "OpenPoly"}
EXTERNAL_PATH = {"dielectric_total": f"{DATA_DIR}/dielectric_independent_dataset.csv",
                 "refractive_index": f"{DATA_DIR}/refractive_index_independent_dataset.csv",
                 "bandgap_hse06": f"{DATA_DIR}/openpoly_dataset.csv"}
EXTERNAL_COL = {"dielectric_total": "exp_dielectric_constant", "refractive_index": "exp_refractive_index",
                "bandgap_hse06": "bandgap_eV"}
Y_COL = {"dielectric_total": "dielectric_total", "refractive_index": "refractive_index_derived",
         "bandgap_hse06": "bandgap_hse06_eV", "atomization_energy": "atomization_energy_eV_per_atom"}

khazana = pd.read_csv(f"{DATA_DIR}/khazana_dataset.csv")


def get_xy(prop_name):
    y_col = Y_COL[prop_name]
    mask = khazana[y_col].notna()
    df = khazana.loc[mask].reset_index(drop=True)
    feat_cols = get_feature_columns(df, "composition_only")
    return df, df[feat_cols], df[y_col], feat_cols


def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/{name}", dpi=280)
    plt.close(fig)
    print(f"  saved {name}")


# =====================================================================
# Figure 1: study design schematic
# =====================================================================
print("Figure 1: study design schematic")
import matplotlib.patches as mpatches
from matplotlib.path import Path

INK = "#1a202c"


def icon_crystal(ax, cx, cy, s, color):
    """Small lattice of connected atoms, for a DFT-computed structure."""
    pts = [(cx - 0.55 * s, cy - 0.3 * s), (cx + 0.05 * s, cy - 0.5 * s), (cx + 0.55 * s, cy - 0.1 * s),
           (cx + 0.3 * s, cy + 0.45 * s), (cx - 0.3 * s, cy + 0.45 * s), (cx - 0.05 * s, cy)]
    bonds = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (5, 0), (5, 2), (5, 4)]
    for a, b in bonds:
        ax.plot([pts[a][0], pts[b][0]], [pts[a][1], pts[b][1]], color=color, linewidth=1.3, zorder=3)
    for px, py in pts:
        ax.add_patch(plt.Circle((px, py), 0.06 * s, facecolor="white", edgecolor=color, linewidth=1.3, zorder=4))


def icon_network(ax, cx, cy, s, color):
    """Small branching tree / network, for the model benchmark."""
    root = (cx, cy + 0.42 * s)
    mids = [(cx - 0.35 * s, cy + 0.05 * s), (cx + 0.35 * s, cy + 0.05 * s)]
    leaves = [(cx - 0.55 * s, cy - 0.42 * s), (cx - 0.15 * s, cy - 0.42 * s),
              (cx + 0.15 * s, cy - 0.42 * s), (cx + 0.55 * s, cy - 0.42 * s)]
    for m in mids:
        ax.plot([root[0], m[0]], [root[1], m[1]], color=color, linewidth=1.3, zorder=3)
    for m, leaf_pair in zip(mids, [leaves[:2], leaves[2:]]):
        for lf in leaf_pair:
            ax.plot([m[0], lf[0]], [m[1], lf[1]], color=color, linewidth=1.3, zorder=3)
    for node in [root] + mids + leaves:
        ax.add_patch(plt.Circle(node, 0.065 * s, facecolor="white", edgecolor=color, linewidth=1.3, zorder=4))


def icon_capacitor(ax, cx, cy, s, color):
    """Two parallel plates with a field line, for dielectric constant."""
    ax.plot([cx - 0.35 * s, cx - 0.35 * s], [cy - 0.45 * s, cy + 0.45 * s], color=color, linewidth=2.2, zorder=3)
    ax.plot([cx + 0.35 * s, cx + 0.35 * s], [cy - 0.45 * s, cy + 0.45 * s], color=color, linewidth=2.2, zorder=3)
    for yy in [-0.25, 0, 0.25]:
        ax.annotate("", xy=(cx + 0.3 * s, cy + yy * s), xytext=(cx - 0.3 * s, cy + yy * s),
                    arrowprops=dict(arrowstyle="-|>", color=color, linewidth=1.0, alpha=0.75))


def icon_prism(ax, cx, cy, s, color):
    """Triangle with a bending ray, for refractive index."""
    tri = plt.Polygon([(cx - 0.4 * s, cy - 0.4 * s), (cx + 0.4 * s, cy - 0.4 * s), (cx, cy + 0.45 * s)],
                       closed=True, facecolor="white", edgecolor=color, linewidth=1.5, zorder=3)
    ax.add_patch(tri)
    ax.plot([cx - 0.75 * s, cx - 0.08 * s], [cy + 0.05 * s, cy - 0.05 * s], color=color, linewidth=1.3, zorder=4)
    ax.plot([cx + 0.1 * s, cx + 0.75 * s], [cy - 0.1 * s, cy - 0.38 * s], color=color, linewidth=1.3, zorder=4)


def icon_bandgap(ax, cx, cy, s, color):
    """Two horizontal bars with a gap, for electronic band gap."""
    ax.plot([cx - 0.45 * s, cx + 0.45 * s], [cy + 0.3 * s, cy + 0.3 * s], color=color, linewidth=2.2, zorder=3)
    ax.plot([cx - 0.45 * s, cx + 0.45 * s], [cy - 0.3 * s, cy - 0.3 * s], color=color, linewidth=2.2, zorder=3)
    ax.annotate("", xy=(cx, cy + 0.22 * s), xytext=(cx, cy - 0.22 * s),
                arrowprops=dict(arrowstyle="<|-|>", color=color, linewidth=1.0))


def icon_atom_chain(ax, cx, cy, s, color):
    """Small repeat-unit chain, for a generic molecular/polymer target."""
    xs = [cx - 0.5 * s, cx - 0.17 * s, cx + 0.17 * s, cx + 0.5 * s]
    ys = [cy - 0.15 * s, cy + 0.25 * s, cy - 0.15 * s, cy + 0.25 * s]
    ax.plot(xs, ys, color=color, linewidth=1.5, zorder=3)
    for x, y in zip(xs, ys):
        ax.add_patch(plt.Circle((x, y), 0.07 * s, facecolor="white", edgecolor=color, linewidth=1.3, zorder=4))


def icon_scale(ax, cx, cy, s, color):
    """A balance scale, for the zero-shot DFT-vs-reality comparison result."""
    ax.plot([cx, cx], [cy - 0.45 * s, cy + 0.45 * s], color=color, linewidth=1.6, zorder=3)
    ax.plot([cx - 0.5 * s, cx + 0.5 * s], [cy + 0.35 * s, cy + 0.35 * s], color=color, linewidth=1.6, zorder=3)
    for side in (-1, 1):
        px = cx + side * 0.5 * s
        ax.plot([px, px], [cy + 0.35 * s, cy + 0.08 * s], color=color, linewidth=1.0, zorder=3)
        arc = mpatches.Arc((px, cy + 0.08 * s), 0.34 * s, 0.22 * s, theta1=180, theta2=360,
                            color=color, linewidth=1.4, zorder=3)
        ax.add_patch(arc)
    ax.add_patch(plt.Polygon([(cx - 0.12 * s, cy - 0.45 * s), (cx + 0.12 * s, cy - 0.45 * s), (cx, cy - 0.25 * s)],
                              closed=True, facecolor=color, edgecolor=color, zorder=3))


fig, ax = plt.subplots(figsize=(12, 5.4))
ax.axis("off")
ax.set_xlim(0, 12); ax.set_ylim(0, 5.4)

stages = [
    (0.35, 1.5, 2.35, 2.6, "Khazana polymer genome\n1073 structures, DFT computed",
     PALETTE["deep_indigo"], icon_crystal),
    (3.15, 1.5, 2.35, 2.6, "16 model family benchmark\ncomposition descriptors",
     PALETTE["slate_charcoal"], icon_network),
]
targets = [
    (5.95, 3.45, 2.75, 1.25, "Dielectric constant and\nrefractive index\n(real measured)",
     PALETTE["terracotta_rose"], icon_capacitor),
    (5.95, 2.08, 2.75, 1.25, "Band gap\n(real measured,\nOpenPoly literature data)",
     PALETTE["burnt_sienna"], icon_bandgap),
    (5.95, 0.71, 2.75, 1.25, "Atomization energy\n(in distribution only)",
     PALETTE["sage_olive"], icon_atom_chain),
]
result = (9.3, 1.5, 2.35, 2.6, "Does the DFT prediction\nmatch reality, property\nby property?",
          PALETTE["burgundy_wine"], icon_scale)

for x, y, w, h, label, color, icon_fn in stages:
    card = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.09",
                                    facecolor="white", edgecolor=color, linewidth=1.6, zorder=2)
    ax.add_patch(card)
    icon_fn(ax, x + w / 2, y + h - 0.8, min(w, h) * 0.46, color)
    ax.text(x + w / 2, y + 0.65, label, ha="center", va="center", fontsize=8.7, color=INK, linespacing=1.6)

for x, y, w, h, label, color, icon_fn in targets:
    card = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.09",
                                    facecolor="white", edgecolor=color, linewidth=1.6, zorder=2)
    ax.add_patch(card)
    icon_fn(ax, x + 0.5, y + h / 2, 0.42, color)
    ax.text(x + w / 2 + 0.35, y + h / 2, label, ha="center", va="center", fontsize=8.3, color=INK, linespacing=1.5)

x, y, w, h, label, color, icon_fn = result
card = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.09",
                                facecolor="white", edgecolor=color, linewidth=1.6, zorder=2)
ax.add_patch(card)
icon_fn(ax, x + w / 2, y + h - 0.82, min(w, h) * 0.46, color)
ax.text(x + w / 2, y + 0.68, label, ha="center", va="center", fontsize=8.5, color=INK, linespacing=1.6)

arrow_kw = dict(arrowstyle="-|>", color=INK, linewidth=1.2, mutation_scale=14)
ax.annotate("", xy=(3.1, 2.8), xytext=(2.75, 2.8), arrowprops=arrow_kw)
for ty in [4.075, 2.705, 1.335]:
    ax.annotate("", xy=(5.9, ty), xytext=(5.55, 2.8),
                arrowprops=dict(arrowstyle="-|>", color=INK, linewidth=1.1, mutation_scale=12,
                                 connectionstyle="arc3,rad=0.0"))
for ty in [4.075, 2.705, 1.335]:
    ax.annotate("", xy=(9.3, 2.8), xytext=(8.75, ty),
                arrowprops=dict(arrowstyle="-|>", color=INK, linewidth=1.1, mutation_scale=12,
                                 connectionstyle="arc3,rad=0.0"))

ax.text(6, 5.1, "Does a DFT prediction platform actually predict reality?", ha="center", fontsize=12,
        color=INK, style="italic")
border = plt.Rectangle((0.08, 0.08), 11.84, 5.24, fill=False, edgecolor=INK, linewidth=1.3, zorder=1000)
ax.add_patch(border)
savefig(fig, "fig01_study_design.png")

# =====================================================================
# Figure 2: dataset composition (Khazana vs external, by property)
# =====================================================================
print("Figure 2: dataset composition")
comp = pd.read_csv(f"{TABLES_DIR}/dataset_composition.csv")
fig, axes = grid_2x2(figsize=(11, 9.5))
for i, prop_name in enumerate(PROPERTIES):
    ax = axes[i]
    sub = comp[comp["property"] == prop_name]
    colors = [PALETTE["deep_indigo"] if "Khazana" in d else PALETTE["terracotta_rose"] for d in sub["dataset"]]
    ax.bar([clean_label(d) for d in sub["dataset"]], sub["n"], color=colors)
    ax.set_title(PROP_TITLE[prop_name], fontsize=10)
    ax.set_ylabel("Number of structures")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=8)
    panel_tag(ax, PANEL_LABELS[i])
savefig(fig, "fig02_dataset_composition.png")

# =====================================================================
# Figure 3: parity plots, in distribution, 4 panels
# =====================================================================
print("Figure 3: parity, in distribution")
id_metrics = pd.read_csv(f"{DATA_DIR}/results_in_distribution_metrics.csv")
fig, axes = grid_2x2(figsize=(11.5, 9.8))
for i, prop_name in enumerate(PROPERTIES):
    ax = axes[i]
    co = id_metrics[(id_metrics["property"] == prop_name) & (id_metrics["feature_group"] == "composition_only")]
    best_model = co.loc[co["MAE"].idxmin(), "model"]
    df, X, y, feat_cols = get_xy(prop_name)
    models_path = f"{BASE_DIR}/models/{prop_name}_composition_only_models.joblib"
    if os.path.exists(models_path):
        m = joblib.load(models_path)[best_model]
        pred = m.predict(X)
        ax.scatter(y, pred, s=14, alpha=0.8, color=PROPERTY_COLOR[prop_name], edgecolors="#1a202c", linewidth=0.3)
        lims = [min(y.min(), pred.min()), max(y.max(), pred.max())]
        ax.plot(lims, lims, "--", color=REFERENCE_GRAY, linewidth=1)
    ax.set_title(f"{PROP_TITLE[prop_name]}\n{clean_label(best_model)}", fontsize=9.5)
    ax.set_xlabel("True (Khazana DFT)")
    ax.set_ylabel("Predicted")
    panel_tag(ax, PANEL_LABELS[i])
savefig(fig, "fig03_parity_in_distribution.png")

# =====================================================================
# Figure 4: parity plots, zero shot external transfer, 3 panels
# =====================================================================
print("Figure 4: parity, zero shot")
ood_metrics = pd.read_csv(f"{DATA_DIR}/results_ood_zeroshot_metrics.csv")
fig, axes = grid_triangle(figsize=(12, 8.6))
for i, prop_name in enumerate(EXTERNAL_PROPS):
    ax = axes[i]
    df, X, y, feat_cols = get_xy(prop_name)
    ext = pd.read_csv(EXTERNAL_PATH[prop_name])
    ext_col = EXTERNAL_COL[prop_name]
    ext_valid = ext[ext_col].notna() & ext.get("khazana_element_set_match", pd.Series([True] * len(ext))).fillna(False)
    ext_sub = ext.loc[ext_valid]
    models_path = f"{BASE_DIR}/models/{prop_name}_composition_only_models.joblib"
    co = ood_metrics[(ood_metrics["property"] == prop_name) & (ood_metrics["overlap_tier"] == "all_element_set_match")]
    best_model = co.loc[co["MAE"].idxmin(), "model"]
    m = joblib.load(models_path)[best_model]
    pred = m.predict(ext_sub[feat_cols])
    y_ext = ext_sub[ext_col].to_numpy()
    near_exact = ext_sub["khazana_near_exact_stoichiometry"].fillna(False).to_numpy()
    ax.scatter(y_ext[~near_exact], pred[~near_exact], s=20, alpha=0.85, color=PALETTE["steel_cyan"],
               label="Element set match", edgecolors="#1a202c", linewidth=0.3)
    ax.scatter(y_ext[near_exact], pred[near_exact], s=22, alpha=0.95, color=PALETTE["terracotta_rose"],
               label="Near exact stoichiometry", edgecolors="#1a202c", linewidth=0.3)
    lims = [min(y_ext.min(), pred.min()), max(y_ext.max(), pred.max())]
    ax.plot(lims, lims, "--", color=REFERENCE_GRAY, linewidth=1)
    ax.set_title(f"{PROP_TITLE[prop_name]} -> {EXTERNAL_NAME[prop_name]}\n{clean_label(best_model)}", fontsize=9)
    ax.set_xlabel("True (real measured)")
    ax.set_ylabel("Predicted")
    if i == 0:
        ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    panel_tag(ax, PANEL_LABELS[i])
savefig(fig, "fig04_parity_zero_shot.png")

# =====================================================================
# Figure 5: 16-model comparison bars, 4 panels
# =====================================================================
print("Figure 5: model comparison")
fig, axes = grid_2x2(figsize=(12, 11))
for i, prop_name in enumerate(PROPERTIES):
    ax = axes[i]
    co = id_metrics[(id_metrics["property"] == prop_name) & (id_metrics["feature_group"] == "composition_only")].sort_values("MAE")
    ax.barh([clean_label(m) for m in co["model"]], co["MAE"], color=PROPERTY_COLOR[prop_name])
    ax.set_title(PROP_TITLE[prop_name], fontsize=10)
    ax.set_xlabel("In distribution MAE")
    ax.invert_yaxis()
    ax.tick_params(axis="y", labelsize=7.5)
    panel_tag(ax, PANEL_LABELS[i])
savefig(fig, "fig05_model_comparison.png")

# =====================================================================
# Figure 6: attribution agreement (SHAP / permutation / LIME)
# Split into two 2-panel figures (6a, 6b) rather than one cramped 4-panel row.
# =====================================================================
print("Figure 6: attribution agreement")
attr = pd.read_csv(f"{TABLES_DIR}/attribution_summary.csv")
teal_seq = LinearSegmentedColormap.from_list("teal_seq", ["#FFFFFF", PALETTE["forest_teal"]])


def build_attribution_pair(prop_pair, out_name):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    fig.subplots_adjust(wspace=0.55)
    im = None
    for i, prop_name in enumerate(prop_pair):
        row = attr[attr["property"] == prop_name].iloc[0]
        ax = axes[i]
        try:
            shap_list = [clean_label(s) for s in eval(row["top5_shap"], {"np": __import__("numpy")})]
            perm_list = [clean_label(s) for s in eval(row["top5_permutation"], {"np": __import__("numpy")})]
            lime_list = [clean_label(s) for s in eval(row["top5_lime"], {"np": __import__("numpy")})]
        except Exception:
            shap_list, perm_list, lime_list = [], [], []
        all_feats = list(dict.fromkeys(shap_list + perm_list + lime_list))[:8]
        methods = ["SHAP", "Permutation", "LIME"]
        mat = np.zeros((len(all_feats), 3))
        for fi, f in enumerate(all_feats):
            for mj, lst in enumerate([shap_list, perm_list, lime_list]):
                if f in lst:
                    mat[fi, mj] = 5 - lst.index(f)
        im = ax.imshow(mat, cmap=teal_seq, vmin=0, vmax=5, aspect="auto")
        for fi in range(len(all_feats)):
            for mj in range(3):
                rank = int(6 - mat[fi, mj]) if mat[fi, mj] > 0 else None
                if rank is not None:
                    txt_color = "white" if mat[fi, mj] > 2.5 else "#1a202c"
                    ax.text(mj, fi, str(rank), ha="center", va="center", fontsize=8.5, color=txt_color)
        ax.set_xticks(range(3)); ax.set_xticklabels(methods, rotation=45, ha="right", fontsize=9)
        ax.set_yticks(range(len(all_feats))); ax.set_yticklabels(all_feats, fontsize=8)
        ax.set_title(PROP_TITLE[prop_name], fontsize=10.5)
        panel_tag(ax, PANEL_LABELS[i])
    cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, ticks=[0.5, 4.5])
    cbar.ax.set_yticklabels(["Not in top 5", "Rank 1"])
    cbar.set_label("Importance rank\n(numbers in cells, 1 = most important)", fontsize=8)
    fig.savefig(f"{FIG_DIR}/{out_name}.png", dpi=280, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out_name}.png")


build_attribution_pair(["dielectric_total", "refractive_index"], "fig06a_attribution_agreement")
build_attribution_pair(["bandgap_hse06", "atomization_energy"], "fig06b_attribution_agreement")

# =====================================================================
# Figure 7: SHAP beeswarm
# Split into two 2-panel figures (7a, 7b), same pattern as fig12a/fig12b,
# since the dense per-feature y-tick labels need real horizontal room.
# =====================================================================
print("Figure 7: SHAP beeswarm")
try:
    shap_store = joblib.load(f"{DATA_DIR}/shap_value_arrays.joblib")

    def build_beeswarm_pair(prop_pair, out_name):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
        fig.subplots_adjust(wspace=0.55)
        for i, prop_name in enumerate(prop_pair):
            ax = axes[i]
            sv = shap_store[prop_name]["shap_values"]
            Xv = shap_store[prop_name]["X"]
            feats = [clean_label(f) for f in shap_store[prop_name]["feat_cols"]]
            mean_abs = np.abs(sv).mean(axis=0)
            top10 = np.argsort(mean_abs)[::-1][:10]
            rng = np.random.default_rng(0)
            for row_pos, fidx in enumerate(top10):
                vals = sv[:, fidx]
                feat_vals = Xv[:, fidx]
                norm = (feat_vals - feat_vals.min()) / (feat_vals.max() - feat_vals.min() + 1e-12)
                jitter = rng.normal(0, 0.12, size=len(vals))
                colors = TEAL_ROSE(norm)
                ax.scatter(vals, row_pos + jitter, s=9, alpha=0.85, c=colors, edgecolors="none")
            ax.set_yticks(range(len(top10)))
            ax.set_yticklabels([feats[j] for j in top10], fontsize=8.5)
            ax.axvline(0, color=REFERENCE_GRAY, linewidth=0.8, linestyle="--")
            ax.set_xlabel("SHAP value")
            ax.set_title(PROP_TITLE[prop_name], fontsize=10.5)
            ax.invert_yaxis()
            panel_tag(ax, PANEL_LABELS[i])
        sm = plt.cm.ScalarMappable(cmap=TEAL_ROSE, norm=matplotlib.colors.Normalize(vmin=0, vmax=1))
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=axes, fraction=0.03, pad=0.02, ticks=[0, 1])
        cbar.ax.set_yticklabels(["Low", "High"])
        cbar.set_label("Feature value", fontsize=9)
        fig.savefig(f"{FIG_DIR}/{out_name}.png", dpi=280, bbox_inches="tight")
        plt.close(fig)
        print(f"  saved {out_name}.png")

    build_beeswarm_pair(["dielectric_total", "refractive_index"], "fig07a_shap_beeswarm")
    build_beeswarm_pair(["bandgap_hse06", "atomization_energy"], "fig07b_shap_beeswarm")
except FileNotFoundError:
    print("  SKIPPED: shap_value_arrays.joblib not found yet (run script 08 first)")

# =====================================================================
# Figures 8-11: representation analysis (PCA / t-SNE / UMAP), one figure per property, 3 panels
# =====================================================================
print("Figures 8-11: representation analysis")
for fig_idx, prop_name in enumerate(PROPERTIES, start=8):
    df, X, y, feat_cols = get_xy(prop_name)
    Xs = StandardScaler().fit_transform(X)
    pca_coords = PCA(n_components=2, random_state=0).fit_transform(Xs)
    tsne_coords = TSNE(n_components=2, random_state=0, perplexity=30, init="pca").fit_transform(Xs)
    umap_coords = umap.UMAP(n_components=2, random_state=0).fit_transform(Xs)
    fig, axes = grid_triangle(figsize=(10, 8.6))
    for j, (name, coords) in enumerate([("PCA", pca_coords), ("tSNE", tsne_coords), ("UMAP", umap_coords)]):
        ax = axes[j]
        sca = ax.scatter(coords[:, 0], coords[:, 1], c=y, cmap=TEAL_ROSE, s=13, alpha=0.9, edgecolors="#1a202c", linewidth=0.15)
        ax.set_title(name, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
        panel_tag(ax, PANEL_LABELS[j])
    fig.suptitle(PROP_TITLE[prop_name], fontsize=11, y=1.02)
    cbar = fig.colorbar(sca, ax=axes, fraction=0.025, pad=0.02)
    cbar.set_label(PROP_TITLE[prop_name], fontsize=8)
    fig.savefig(f"{FIG_DIR}/fig{fig_idx:02d}_representation_{prop_name.replace('_', '-')}.png", dpi=280, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved fig{fig_idx:02d}_representation_{prop_name.replace('_', '-')}.png")

# =====================================================================
# Figure 12: feature correlation heatmap
# Split into two 2-panel figures (12a, 12b) rather than one cramped 2x2
# where top-row tick labels collided with bottom-row titles.
# =====================================================================
print("Figure 12: feature correlation heatmap")
try:
    corr_store = joblib.load(f"{DATA_DIR}/feature_correlation_matrices.joblib")

    def build_corr_pair(prop_pair, out_name):
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8))
        fig.subplots_adjust(wspace=0.5)
        im = None
        for i, prop_name in enumerate(prop_pair):
            ax = axes[i]
            feats = [clean_label(f) for f in corr_store[prop_name]["features"]]
            corr = corr_store[prop_name]["corr"]
            im = ax.imshow(corr, cmap=TEAL_ROSE, vmin=-1, vmax=1)
            ax.set_xticks(range(len(feats))); ax.set_xticklabels(feats, rotation=90, fontsize=7.5)
            ax.set_yticks(range(len(feats))); ax.set_yticklabels(feats, fontsize=7.5)
            ax.set_title(PROP_TITLE[prop_name], fontsize=10.5)
            panel_tag(ax, PANEL_LABELS[i])
        fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
        fig.savefig(f"{FIG_DIR}/{out_name}.png", dpi=280, bbox_inches="tight")
        plt.close(fig)
        print(f"  saved {out_name}.png")

    build_corr_pair(["dielectric_total", "refractive_index"], "fig12a_feature_correlation_heatmap")
    build_corr_pair(["bandgap_hse06", "atomization_energy"], "fig12b_feature_correlation_heatmap")
except FileNotFoundError:
    print("  SKIPPED: feature_correlation_matrices.joblib not found yet")

# =====================================================================
# Figure 13: Williams applicability-domain plot, 3 panels
# =====================================================================
print("Figure 13: Williams plot")
from sklearn.linear_model import LinearRegression
fig, axes = grid_triangle(figsize=(12.5, 9))
for i, prop_name in enumerate(EXTERNAL_PROPS):
    ax = axes[i]
    df, X, y, feat_cols = get_xy(prop_name)
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    lr = LinearRegression().fit(Xs, y)
    resid = y.to_numpy() - lr.predict(Xs)
    sigma = resid.std()
    std_resid_train = resid / sigma
    XtX_inv = np.linalg.pinv(Xs.T @ Xs)
    h_train = np.einsum("ij,jk,ik->i", Xs, XtX_inv, Xs)
    p = Xs.shape[1]
    h_star = 3 * (p + 1) / len(X)

    ext = pd.read_csv(EXTERNAL_PATH[prop_name])
    ext_col = EXTERNAL_COL[prop_name]
    ext_valid = ext[ext_col].notna() & ext.get("khazana_element_set_match", pd.Series([True] * len(ext))).fillna(False)
    ext_sub = ext.loc[ext_valid]
    missing = set(feat_cols) - set(ext_sub.columns)
    if not missing:
        Xext_s = scaler.transform(ext_sub[feat_cols])
        resid_ext = ext_sub[ext_col].to_numpy() - lr.predict(Xext_s)
        std_resid_ext = resid_ext / sigma
        h_ext = np.einsum("ij,jk,ik->i", Xext_s, XtX_inv, Xext_s)
        near_exact = ext_sub["khazana_near_exact_stoichiometry"].fillna(False).to_numpy()
        ax.scatter(h_ext[~near_exact], std_resid_ext[~near_exact], s=20, alpha=0.85, color=PALETTE["steel_cyan"],
                   label="External, element set match", edgecolors="#1a202c", linewidth=0.3)
        ax.scatter(h_ext[near_exact], std_resid_ext[near_exact], s=22, alpha=0.95, color=PALETTE["terracotta_rose"],
                   label="External, near exact stoich.", edgecolors="#1a202c", linewidth=0.3)
    ax.scatter(h_train, std_resid_train, s=12, alpha=0.65, color=PALETTE["deep_indigo"], label="Khazana training set")
    ax.axvline(h_star, linestyle="--", color=REFERENCE_GRAY, linewidth=1)
    ax.axhline(3, linestyle=":", color=REFERENCE_GRAY, linewidth=0.8)
    ax.axhline(-3, linestyle=":", color=REFERENCE_GRAY, linewidth=0.8)
    ax.set_xlabel("Leverage")
    ax.set_ylabel("Standardized residual")
    ax.set_title(PROP_TITLE[prop_name], fontsize=9.5)
    if i == 0:
        ax.legend(fontsize=7, frameon=False, loc="upper right")
    panel_tag(ax, PANEL_LABELS[i])
savefig(fig, "fig13_williams_plot.png")

# =====================================================================
# Figure 14: learning curves, 4 panels
# =====================================================================
print("Figure 14: learning curves")
lc = pd.read_csv(f"{TABLES_DIR}/learning_curves.csv")
fig, axes = grid_2x2(figsize=(11.5, 9))
for i, prop_name in enumerate(PROPERTIES):
    ax = axes[i]
    sub = lc[lc["property"] == prop_name]
    ax.plot(sub["train_size"], sub["train_MAE"], "o-", label="Train", color=PALETTE["deep_indigo"])
    ax.plot(sub["train_size"], sub["cv_MAE"], "o-", label="Cross validation", color=PALETTE["terracotta_rose"])
    ax.set_title(PROP_TITLE[prop_name], fontsize=9.5)
    ax.set_xlabel("Training set size")
    ax.set_ylabel("MAE")
    ax.legend(fontsize=8, frameon=False)
    panel_tag(ax, PANEL_LABELS[i])
savefig(fig, "fig14_learning_curves.png")

# =====================================================================
# Figure 15: Pareto frontier -- FIXED: color-coded by model family + legend, no per-point text
# =====================================================================
print("Figure 15: Pareto frontier (color legend, fixed)")
pareto = pd.read_csv(f"{TABLES_DIR}/pareto_frontier_cost_accuracy.csv")
all_models = sorted(pareto["model"].unique())
style_map = model_style_map(all_models)
fig, axes = grid_2x2(figsize=(12.5, 10.5))
for i, prop_name in enumerate(PROPERTIES):
    ax = axes[i]
    sub = pareto[pareto["property"] == prop_name]
    for _, r in sub.iterrows():
        color, marker = style_map[r["model"]]
        ax.scatter(r["fit_time_s"], r["MAE"], s=60, color=color, marker=marker, edgecolors="#1a202c", linewidth=0.4)
    ax.set_xscale("log")
    ax.set_xlabel("Fit time, seconds (log scale)")
    ax.set_ylabel("MAE")
    ax.set_title(PROP_TITLE[prop_name], fontsize=9.5)
    panel_tag(ax, PANEL_LABELS[i])
handles = [plt.Line2D([0], [0], marker=style_map[m][1], linestyle="", color=style_map[m][0], markeredgecolor="#1a202c",
                       markersize=7, label=clean_label(m)) for m in all_models]
fig.subplots_adjust(hspace=0.35, wspace=0.3, bottom=0.18)
fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.savefig(f"{FIG_DIR}/fig15_pareto_frontier.png", dpi=280, bbox_inches="tight")
plt.close(fig)
print("  saved fig15_pareto_frontier.png")

# =====================================================================
# Figure 16: robustness (noise injection) + bias-variance, 2 panels
# =====================================================================
print("Figure 16: robustness + bias variance")
robust = pd.read_csv(f"{TABLES_DIR}/robustness_noise_injection.csv")
bv = pd.read_csv(f"{TABLES_DIR}/bias_variance_decomposition.csv")
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
ax = axes[0]
for prop_name in PROPERTIES:
    sub = robust[robust["property"] == prop_name]
    ax.plot(sub["noise_level_frac_of_std"] * 100, sub["MAE_degradation_pct"], "o-",
            label=PROP_TITLE[prop_name], color=PROPERTY_COLOR[prop_name])
ax.set_xlabel("Feature noise, percent of standard deviation")
ax.set_ylabel("MAE degradation, percent")
ax.legend(fontsize=7.5, frameon=False)
panel_tag(ax, "a")

ax2 = axes[1]
x = np.arange(len(bv))
ax2.bar(x, bv["bias_sq_frac_of_MSE"] * 100, label="Bias squared over MSE", color=PALETTE["deep_indigo"])
ax2.bar(x, bv["variance_frac_of_MSE"] * 100, bottom=bv["bias_sq_frac_of_MSE"] * 100,
        label="Variance over MSE", color=PALETTE["warm_ochre"])
ax2.set_xticks(x); ax2.set_xticklabels([PROP_TITLE[p] for p in bv["property"]], rotation=30, ha="right", fontsize=8)
ax2.set_ylabel("Percent of MSE")
ax2.legend(fontsize=8, frameon=False)
panel_tag(ax2, "b")
savefig(fig, "fig16_robustness_bias_variance.png")

# =====================================================================
# Figure 17: hyperparameter sensitivity, 4 panels
# =====================================================================
print("Figure 17: hyperparameter sensitivity")
hp = pd.read_csv(f"{TABLES_DIR}/hyperparameter_sensitivity.csv")
fig, axes = grid_2x2(figsize=(11.5, 9))
for i, prop_name in enumerate(PROPERTIES):
    ax = axes[i]
    sub = hp[hp["property"] == prop_name]
    pivot = sub.pivot(index="max_depth", columns="n_estimators", values="MAE")
    im = ax.imshow(pivot.values, cmap=TEAL_ROSE.reversed(), aspect="auto")
    ax.set_xticks(range(len(pivot.columns))); ax.set_xticklabels(pivot.columns, fontsize=8)
    ax.set_yticks(range(len(pivot.index))); ax.set_yticklabels(pivot.index, fontsize=8)
    ax.set_xlabel("Number of estimators"); ax.set_ylabel("Max depth")
    ax.set_title(PROP_TITLE[prop_name], fontsize=9.5)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    panel_tag(ax, PANEL_LABELS[i])
savefig(fig, "fig17_hyperparameter_sensitivity.png")

# =====================================================================
# Figure 18: Taylor diagram, 4 panels
# =====================================================================
print("Figure 18: Taylor diagram")
try:
    taylor = pd.read_csv(f"{TABLES_DIR}/taylor_diagram_stats.csv")
    all_models = sorted(taylor["model"].unique())
    style_map = model_style_map(all_models)
    fig, polar_axes = grid_2x2_polar(figsize=(11, 10.5))
    for i, prop_name in enumerate(PROPERTIES):
        ax = polar_axes[i]
        sub = taylor[taylor["property"] == prop_name]
        ref_std = sub["std_ref"].iloc[0]
        for _, r in sub.iterrows():
            theta = np.arccos(np.clip(r["correlation"], -1, 1))
            color, marker = style_map[r["model"]]
            ax.scatter(theta, r["std_pred"], s=50, color=color, marker=marker, edgecolors="#1a202c", linewidth=0.4)
        ax.scatter(0, ref_std, marker="*", s=180, color=REFERENCE_GRAY, zorder=10)
        ax.set_thetamin(0); ax.set_thetamax(90)
        ax.set_xlabel("")
        ax.set_title(PROP_TITLE[prop_name], fontsize=9.5, pad=18)
        ax.text(0.97, 1.08, f"({PANEL_LABELS[i]})", transform=ax.transAxes, fontsize=11, fontweight="bold",
                va="top", ha="right")
    handles = [plt.Line2D([0], [0], marker=style_map[m][1], linestyle="", color=style_map[m][0],
                           markeredgecolor="#1a202c", markersize=7, label=clean_label(m)) for m in all_models]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.savefig(f"{FIG_DIR}/fig18_taylor_diagram.png", dpi=280, bbox_inches="tight")
    plt.close(fig)
    print("  saved fig18_taylor_diagram.png")
except FileNotFoundError:
    print("  SKIPPED: taylor_diagram_stats.csv not found yet")

# =====================================================================
# Figure 19: worst residuals highlighted on in-distribution parity, 4 panels
# =====================================================================
print("Figure 19: worst residuals highlighted")
worst = pd.read_csv(f"{TABLES_DIR}/worst_predictions.csv")
fig, axes = grid_2x2(figsize=(11.5, 9.8))
for i, prop_name in enumerate(PROPERTIES):
    ax = axes[i]
    df, X, y, feat_cols = get_xy(prop_name)
    models_path = f"{BASE_DIR}/models/{prop_name}_composition_only_models.joblib"
    co = id_metrics[(id_metrics["property"] == prop_name) & (id_metrics["feature_group"] == "composition_only")]
    best_model = co.loc[co["MAE"].idxmin(), "model"]
    if os.path.exists(models_path):
        m = joblib.load(models_path)[best_model]
        pred = m.predict(X)
        worst_cifs = set(worst[worst["property"] == prop_name]["cif_file"])
        is_worst = df["cif_file"].isin(worst_cifs).to_numpy()
        ax.scatter(y[~is_worst], pred[~is_worst], s=13, alpha=0.7, color=PALETTE["steel_cyan"], edgecolors="none",
                   label="All structures")
        ax.scatter(y[is_worst], pred[is_worst], s=34, alpha=1.0, color=PALETTE["burgundy_wine"], edgecolors="#1a202c", linewidth=0.4,
                   label="Worst 10 residuals")
        lims = [min(y.min(), pred.min()), max(y.max(), pred.max())]
        ax.plot(lims, lims, "--", color=REFERENCE_GRAY, linewidth=1)
    ax.set_title(PROP_TITLE[prop_name], fontsize=9.5)
    ax.set_xlabel("True"); ax.set_ylabel("Predicted")
    if i == 0:
        ax.legend(fontsize=7.5, frameon=False)
    panel_tag(ax, PANEL_LABELS[i])
savefig(fig, "fig19_worst_residuals_highlighted.png")

# =====================================================================
# Figure 20: per-source bias, before vs after offset calibration, 3 panels
# =====================================================================
print("Figure 20: per-source bias calibration")
try:
    biascal = pd.read_csv(f"{TABLES_DIR}/per_source_bias_calibration.csv")
    fig, axes = grid_triangle(figsize=(12.5, 9))
    for i, prop_name in enumerate(EXTERNAL_PROPS):
        ax = axes[i]
        sub = biascal[biascal["property"] == prop_name]
        x = np.arange(len(sub))
        width = 0.35
        ax.bar(x - width / 2, sub["raw_MAE"], width, label="Before offset", color=PALETTE["terracotta_rose"])
        ax.bar(x + width / 2, sub["offset_corrected_MAE"], width, label="After offset", color=PALETTE["forest_teal"])
        ax.set_xticks(x); ax.set_xticklabels([clean_label(str(g))[:14] for g in sub["group"]], rotation=35, ha="right", fontsize=7)
        ax.set_ylabel("MAE")
        ax.set_title(PROP_TITLE[prop_name], fontsize=9.5)
        if i == 0:
            ax.legend(fontsize=8, frameon=False)
        panel_tag(ax, PANEL_LABELS[i])
    savefig(fig, "fig20_per_source_bias_calibration.png")
except FileNotFoundError:
    print("  SKIPPED: per_source_bias_calibration.csv not found yet")

# =====================================================================
# Figure 21: influence-cleaning refit comparison, 1 panel
# =====================================================================
print("Figure 21: influence cleaning refit")
try:
    refit = pd.read_csv(f"{TABLES_DIR}/influence_cleaning_refit.csv")
    fig, ax = plt.subplots(figsize=(7.5, 5))
    x = np.arange(len(refit))
    width = 0.35
    ax.bar(x - width / 2, refit["MAE_before"], width, label="Before removing influential rows", color=PALETTE["slate_charcoal"])
    ax.bar(x + width / 2, refit["MAE_after"], width, label="After removing influential rows", color=PALETTE["forest_teal"])
    ax.set_xticks(x); ax.set_xticklabels([PROP_TITLE[p] for p in refit["property"]], rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("In distribution MAE")
    ax.legend(fontsize=8.5, frameon=False)
    savefig(fig, "fig21_influence_cleaning_refit.png")
except FileNotFoundError:
    print("  SKIPPED: influence_cleaning_refit.csv not found yet")

# =====================================================================
# Figure 22: target-value distribution, Khazana training vs external, 3 panels
# =====================================================================
print("Figure 22: label distribution by source")
fig, axes = grid_triangle(figsize=(12, 8.6))
for i, prop_name in enumerate(EXTERNAL_PROPS):
    ax = axes[i]
    df, X, y, feat_cols = get_xy(prop_name)
    ext = pd.read_csv(EXTERNAL_PATH[prop_name])
    ext_col = EXTERNAL_COL[prop_name]
    ext_valid = ext[ext_col].notna() & ext.get("khazana_element_set_match", pd.Series([True] * len(ext))).fillna(False)
    ext_vals = ext.loc[ext_valid, ext_col]
    ax.hist(y, bins=30, alpha=0.75, color=PALETTE["deep_indigo"], label="Khazana (DFT)", density=True)
    ax.hist(ext_vals, bins=30, alpha=0.75, color=PALETTE["terracotta_rose"], label="External (real measured)", density=True)
    ax.set_title(PROP_TITLE[prop_name], fontsize=9.5)
    ax.set_xlabel(PROP_TITLE[prop_name])
    ax.set_ylabel("Density")
    if i == 0:
        ax.legend(fontsize=8, frameon=False)
    panel_tag(ax, PANEL_LABELS[i])
savefig(fig, "fig22_label_distribution_by_source.png")

# =====================================================================
# Figure 23: Lorenz curve / Gini concentration of Khazana training rows across literature sources
# =====================================================================
print("Figure 23: Lorenz curve of source concentration")
src_counts = khazana["source"].value_counts().sort_values()
cum_sources = np.arange(1, len(src_counts) + 1) / len(src_counts)
cum_rows = np.cumsum(src_counts.values) / src_counts.values.sum()
cum_sources = np.concatenate([[0], cum_sources])
cum_rows = np.concatenate([[0], cum_rows])
gini = 1 - 2 * np.trapezoid(cum_rows, cum_sources)
fig, ax = plt.subplots(figsize=(6.2, 5.6))
ax.plot([0, 1], [0, 1], "--", color=REFERENCE_GRAY, linewidth=1, label="Perfect equality")
ax.plot(cum_sources, cum_rows, color=PALETTE["deep_indigo"], linewidth=2.2, label="Khazana sources")
ax.fill_between(cum_sources, cum_rows, cum_sources, color=PALETTE["deep_indigo"], alpha=0.15)
ax.set_xlabel("Cumulative fraction of literature sources")
ax.set_ylabel("Cumulative fraction of training rows")
ax.set_title(f"Training-data concentration across {len(src_counts)} sources\nGini coefficient = {gini:.2f}", fontsize=10.5)
ax.legend(fontsize=9, frameon=False, loc="upper left")
savefig(fig, "fig23_lorenz_source_concentration.png")

# =====================================================================
# Figure 24: naive (training-mean) baseline vs best model, in distribution, 1 panel
# =====================================================================
print("Figure 24: naive baseline vs model")
naive_rows = []
for prop_name in PROPERTIES:
    df, X, y, feat_cols = get_xy(prop_name)
    naive_mae = np.abs(y - y.mean()).mean()
    co = id_metrics[(id_metrics["property"] == prop_name) & (id_metrics["feature_group"] == "composition_only")]
    best_mae = co["MAE"].min()
    naive_rows.append({"property": prop_name, "naive_MAE": naive_mae, "best_model_MAE": best_mae})
naive_df = pd.DataFrame(naive_rows)
fig, ax = plt.subplots(figsize=(7.5, 5))
x = np.arange(len(naive_df))
width = 0.35
ax.bar(x - width / 2, naive_df["naive_MAE"], width, label="Naive (training mean) baseline", color=PALETTE["slate_charcoal"])
ax.bar(x + width / 2, naive_df["best_model_MAE"], width, label="Best model, in distribution", color=PALETTE["forest_teal"])
ax.set_xticks(x); ax.set_xticklabels([PROP_TITLE[p] for p in naive_df["property"]], rotation=20, ha="right", fontsize=9)
ax.set_ylabel("MAE")
ax.legend(fontsize=8.5, frameon=False)
savefig(fig, "fig24_naive_baseline_comparison.png")

# =====================================================================
# Figure 25: covariate shift -- top feature distribution, Khazana vs external, 3 panels
# =====================================================================
print("Figure 25: covariate shift")
fig, axes = grid_triangle(figsize=(12, 8.6))
for i, prop_name in enumerate(EXTERNAL_PROPS):
    ax = axes[i]
    df, X, y, feat_cols = get_xy(prop_name)
    row = attr[attr["property"] == prop_name].iloc[0]
    try:
        top_feat_raw = eval(row["top5_shap"], {"np": __import__("numpy")})[0]
    except Exception:
        top_feat_raw = feat_cols[0]
    ext = pd.read_csv(EXTERNAL_PATH[prop_name])
    ext_col = EXTERNAL_COL[prop_name]
    ext_valid = ext[ext_col].notna() & ext.get("khazana_element_set_match", pd.Series([True] * len(ext))).fillna(False)
    ext_sub = ext.loc[ext_valid]
    if top_feat_raw in ext_sub.columns and top_feat_raw in X.columns:
        ax.hist(X[top_feat_raw], bins=30, alpha=0.75, color=PALETTE["deep_indigo"], label="Khazana (training)", density=True)
        ax.hist(ext_sub[top_feat_raw], bins=30, alpha=0.75, color=PALETTE["terracotta_rose"], label="External (real measured)", density=True)
    ax.set_title(f"{PROP_TITLE[prop_name]}\ntop feature: {clean_label(top_feat_raw)}", fontsize=9)
    ax.set_xlabel(clean_label(top_feat_raw))
    ax.set_ylabel("Density")
    if i == 0:
        ax.legend(fontsize=7.5, frameon=False)
    panel_tag(ax, PANEL_LABELS[i])
savefig(fig, "fig25_covariate_shift.png")

# =====================================================================
# Figure 26: additional within-Khazana splitting protocols, 1 panel
# =====================================================================
print("Figure 26: additional splitting protocols")
splits = pd.read_csv(f"{TABLES_DIR}/additional_splitting_protocols.csv")
fig, ax = plt.subplots(figsize=(10, 5.5))
protocols = splits["protocol"].unique()
protocol_colors = (SEQUENCE * 2)[:len(protocols)]
pcolor = dict(zip(protocols, protocol_colors))
x = np.arange(len(PROPERTIES))
width = 0.8 / len(protocols)
for j, proto in enumerate(protocols):
    sub = splits[splits["protocol"] == proto].set_index("property").reindex(PROPERTIES)
    ax.bar(x + j * width - 0.4 + width / 2, sub["MAE"], width, label=clean_label(proto), color=pcolor[proto])
ax.set_xticks(x); ax.set_xticklabels([PROP_TITLE[p] for p in PROPERTIES], fontsize=9)
ax.set_ylabel("MAE")
ax.legend(fontsize=7.5, frameon=False, ncol=2)
savefig(fig, "fig26_additional_splitting_protocols.png")

# =====================================================================
# Figure 27: goodness of fit (R2) by model, 4 panels (companion to fig05's MAE bars)
# =====================================================================
print("Figure 27: R2 by model")
fig, axes = grid_2x2(figsize=(12, 11))
for i, prop_name in enumerate(PROPERTIES):
    ax = axes[i]
    co = id_metrics[(id_metrics["property"] == prop_name) & (id_metrics["feature_group"] == "composition_only")].sort_values("R2", ascending=False)
    ax.barh([clean_label(m) for m in co["model"]], co["R2"], color=PROPERTY_COLOR[prop_name])
    ax.set_title(PROP_TITLE[prop_name], fontsize=10)
    ax.set_xlabel("In distribution R-squared")
    ax.invert_yaxis()
    ax.tick_params(axis="y", labelsize=7.5)
    panel_tag(ax, PANEL_LABELS[i])
savefig(fig, "fig27_r2_by_model.png")

# =====================================================================
# Figure 28: uncertainty calibration, nominal vs empirical 95 percent coverage, 1 panel
# =====================================================================
print("Figure 28: uncertainty calibration")
uq = pd.read_csv(f"{TABLES_DIR}/uncertainty_quantification.csv")
fig, ax = plt.subplots(figsize=(7, 5.3))
x = np.arange(len(uq))
ax.bar(x, uq["nominal_95pct_coverage"], color=[PROPERTY_COLOR[p] for p in uq["property"]])
ax.axhline(0.95, linestyle="--", color=REFERENCE_GRAY, linewidth=1.3, label="Nominal 95 percent target")
ax.set_xticks(x); ax.set_xticklabels([PROP_TITLE[p] for p in uq["property"]], rotation=20, ha="right", fontsize=9)
ax.set_ylabel("Empirical coverage at nominal 95 percent")
ax.set_ylim(0, 1.05)
ax.legend(fontsize=8.5, frameon=False)
savefig(fig, "fig28_uncertainty_calibration.png")

print("\nAll figures in the expanded set saved to figures/.")
