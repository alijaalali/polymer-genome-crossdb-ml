"""
Shared plotting style for every figure in this project: a fixed color
palette (no default matplotlib blue/red), a label-cleaning helper that
removes underscores from axis labels/titles/legends (model names,
property names, Magpie feature names), and a panel-tag convention.
Figures use at most 4 subpanels each, for readability.
"""
import re

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Every color is set to a fixed high-saturation / mid-low-value "jewel
# tone" target in HSV space, for real contrast on a white background.
PALETTE = {
    "deep_indigo": "#29158C",
    "steel_cyan": "#1C84B8",
    "forest_teal": "#0D8033",
    "sage_olive": "#94940F",
    "warm_ochre": "#CCB129",
    "terracotta_rose": "#BF2A43",
    "burgundy_wine": "#85144C",
    "plum_violet": "#A62190",
    "burnt_sienna": "#D65F00",
    "slate_charcoal": "#474747",
}

# Primary categorical sequence (property / dataset / series color assignment).
# Ordered so a small-N chart (2-4 series, the common case) leads with
# rose/orange/teal/gold, avoiding a green+purple pair, with green, indigo,
# purple and burgundy as later, less-likely-to-collide extensions.
SEQUENCE = [
    PALETTE["terracotta_rose"], PALETTE["burnt_sienna"], PALETTE["steel_cyan"],
    PALETTE["warm_ochre"], PALETTE["deep_indigo"], PALETTE["forest_teal"],
    PALETTE["plum_violet"], PALETTE["sage_olive"], PALETTE["burgundy_wine"],
]
REFERENCE_GRAY = PALETTE["slate_charcoal"]

# Avoids a green+purple pair across the 4 properties -- rose / indigo /
# orange / teal instead, four hues that stay clearly distinct from each
# other in every multi-property figure.
PROPERTY_COLOR = {
    "dielectric_total": PALETTE["terracotta_rose"],
    "refractive_index": PALETTE["deep_indigo"],
    "bandgap_hse06": PALETTE["burnt_sienna"],
    "atomization_energy": PALETTE["steel_cyan"],
}
TIER_COLOR = {"near_exact": PALETTE["terracotta_rose"], "element_set": PALETTE["steel_cyan"],
              "train": PALETTE["slate_charcoal"]}

# Diverging colormap for heatmaps/colored scatter (avoids a green-purple
# diverging map as well as plain red-blue). Teal <-> neutral <-> rose,
# built from the palette's own forest_teal and terracotta_rose through a
# near-white midpoint.
TEAL_ROSE = LinearSegmentedColormap.from_list(
    "teal_rose", [PALETTE["forest_teal"], "#F5F1EA", PALETTE["terracotta_rose"]]
)

PANEL_LABELS = "abcdefghijklmnop"

plt.rcParams.update({
    "font.size": 11, "axes.labelsize": 11, "axes.titlesize": 12,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9,
    "text.color": "#1a202c", "axes.labelcolor": "#1a202c",
    "xtick.color": "#1a202c", "ytick.color": "#1a202c",
    "axes.edgecolor": "#1a202c",
})


def grid_2x2(figsize):
    """4-panel figures are always a 2x2 grid, never 1x4 (cramped, tiny panels).
    Returns (fig, [ax_a, ax_b, ax_c, ax_d]) in row-major (a,b top; c,d bottom) order."""
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    return fig, [axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]]


def grid_triangle(figsize):
    """3-panel figures: 2 panels on the top row, the 3rd centered on its own
    row below (never a cramped 1x3 row). Returns (fig, [ax_a, ax_b, ax_c])."""
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 4)
    ax_a = fig.add_subplot(gs[0, 0:2])
    ax_b = fig.add_subplot(gs[0, 2:4])
    ax_c = fig.add_subplot(gs[1, 1:3])
    return fig, [ax_a, ax_b, ax_c]


def grid_2x2_polar(figsize):
    """Polar-projection version of grid_2x2, for Taylor-diagram-style figures.
    Extra vertical spacing between rows, since a polar subplot's title sits
    close to its own top edge and otherwise collides with the row above."""
    fig = plt.figure(figsize=figsize)
    axes = [fig.add_subplot(2, 2, i + 1, projection="polar") for i in range(4)]
    fig.subplots_adjust(hspace=0.55, wspace=0.35)
    return fig, axes


def panel_tag(ax, letter):
    """Panel label, placed just above the axes' top-right corner, OUTSIDE
    the plot area itself (never overlapping data points or the title)."""
    ax.text(1.0, 1.04, f"({letter})", transform=ax.transAxes, fontsize=12, fontweight="bold",
            va="bottom", ha="right", color="#1a202c")


_PROP_NATURAL = {
    "dielectric_total": "Dielectric constant",
    "dielectric_constant_total": "Dielectric constant",
    "refractive_index": "Refractive index",
    "refractive_index_derived": "Refractive index",
    "bandgap_hse06": "Band gap (HSE06)",
    "bandgap_hse06_ev": "Band gap (HSE06)",
    "atomization_energy": "Atomization energy",
    "atomization_energy_ev_per_atom": "Atomization energy",
}

MODEL_ORDER = ["RandomForest", "ExtraTrees", "GradientBoosting", "HistGradientBoosting", "XGBoost",
               "LightGBM", "KNN", "KernelRidge_RBF", "SVR_RBF", "SVR_Linear", "Ridge", "Lasso",
               "ElasticNet", "BayesianRidge", "MLP", "GaussianProcess"]
_MARKERS = ["o", "s", "^", "D"]


def model_style_map(models=None):
    """Returns {model_name: (color, marker)}, using all 10 palette colors x 4 marker
    shapes so every one of the 16 model families gets a visually unique combination
    (10 colors alone are not enough to tell 16 series apart unambiguously)."""
    models = models or MODEL_ORDER
    all_colors = list(PALETTE.values())
    combos = [(c, m) for m in _MARKERS for c in all_colors]
    return {model: combos[i % len(combos)] for i, model in enumerate(models)}


_MODEL_NATURAL = {
    "RandomForest": "Random Forest", "ExtraTrees": "Extra Trees",
    "GradientBoosting": "Gradient Boosting", "HistGradientBoosting": "Hist Gradient Boosting",
    "XGBoost": "XGBoost", "LightGBM": "LightGBM", "KNN": "K Nearest Neighbors",
    "KernelRidge_RBF": "Kernel Ridge (RBF)", "SVR_RBF": "Support Vector (RBF)",
    "SVR_Linear": "Support Vector (Linear)", "Ridge": "Ridge", "Lasso": "Lasso",
    "ElasticNet": "Elastic Net", "BayesianRidge": "Bayesian Ridge", "MLP": "Neural Network (MLP)",
    "GaussianProcess": "Gaussian Process",
}


def clean_label(text):
    """Strip underscores and internal jargon prefixes, title-case where sensible,
    for any axis label / legend entry / title that might otherwise show raw
    identifiers like 'dielectric_total' or 'magpie_MagpieData mean NUnfilled'."""
    if text is None:
        return text
    s = str(text)
    key = s.lower()
    if key in _PROP_NATURAL:
        return _PROP_NATURAL[key]
    if s in _MODEL_NATURAL:
        return _MODEL_NATURAL[s]
    s = s.replace("magpie_MagpieData ", "").replace("MagpieData ", "")
    s = s.replace("_", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def clean_list(items):
    return [clean_label(i) for i in items]
