"""
SHAP pairwise feature-interaction-value heatmap, scoped to band gap
(HSE06) only -- the worst of the three real zero-shot failures.
Restricted to this one property because SHAP interaction values are a
TreeExplainer-specific capability: the headline attribution model used
throughout the SHAP analysis (XGBoost) is tree-based and supports it
directly, while the best external models for the other two properties
(linear SVR, kernel ridge) do not have an equivalent native interaction
decomposition.
"""
import os
import sys

import numpy as np
import pandas as pd
import shap
from sklearn.base import clone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_protocols import build_model_zoo, get_feature_columns
from plot_style import clean_label
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = f"{BASE_DIR}/data"
FIG_DIR = f"{BASE_DIR}/figures"
TABLES_DIR = f"{BASE_DIR}/tables"
os.makedirs(TABLES_DIR, exist_ok=True)

PROP_NAME = "bandgap_hse06"
Y_COL = "bandgap_hse06_eV"
BEST_MODEL_NAME = "XGBoost"

khazana = pd.read_csv(f"{DATA_DIR}/khazana_dataset.csv")
mask = khazana[Y_COL].notna()
df = khazana.loc[mask].reset_index(drop=True)
feat_cols = get_feature_columns(df, "composition_only")
X, y = df[feat_cols], df[Y_COL]

model = clone(build_model_zoo()[BEST_MODEL_NAME]).fit(X, y)

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X.values)
mean_abs_shap = np.abs(shap_values).mean(axis=0)
top10_idx = np.argsort(mean_abs_shap)[::-1][:10]
top10 = [feat_cols[i] for i in top10_idx]

# Interaction values are O(n * p^2); restrict to a representative sample,
# not the full training set, for tractability.
rng = np.random.default_rng(0)
sample_n = min(300, len(X))
sample_idx = rng.choice(len(X), size=sample_n, replace=False)
X_sample = X.values[sample_idx]

interaction_values = explainer.shap_interaction_values(X_sample)  # (n, p, p)
inter_sub = interaction_values[:, top10_idx, :][:, :, top10_idx]
mean_abs_inter = np.abs(inter_sub).mean(axis=0)

labels = [clean_label(f) for f in top10]
inter_df = pd.DataFrame(mean_abs_inter, index=labels, columns=labels)
inter_df.to_csv(f"{TABLES_DIR}/shap_interaction_top10_bandgap.csv")
print(inter_df.round(3).to_string())

fig, ax = plt.subplots(figsize=(11.5, 10.0))
im = ax.imshow(mean_abs_inter, cmap="viridis")
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=11)
ax.set_yticks(range(len(labels)))
ax.set_yticklabels(labels, fontsize=11)
for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(j, i, f"{mean_abs_inter[i, j]:.3f}", ha="center", va="center", fontsize=10,
                color="white" if mean_abs_inter[i, j] < mean_abs_inter.max() * 0.6 else "black")
cbar = fig.colorbar(im, ax=ax, label="Mean |SHAP interaction value| (eV)", fraction=0.046, pad=0.04)
cbar.ax.tick_params(labelsize=11)
cbar.set_label("Mean |SHAP interaction value| (eV)", fontsize=12)
ax.set_title(f"SHAP pairwise feature-interaction strength, top-10 features\n"
             f"Band gap (HSE06), XGBoost, in-distribution sample ($n$={sample_n})", fontsize=13)
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig30_shap_interaction_bandgap.png", dpi=280, bbox_inches="tight")
print("saved figures/fig30_shap_interaction_bandgap.png")
