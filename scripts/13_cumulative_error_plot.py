"""
Cumulative-frequency-of-error plot (empirical CDF of absolute error) for
zero-shot transfer to the three real experimental test sets. One curve
per property, each using the best external model for that property
(all_element_set_match tier, matching the headline numbers in Table 3),
no retraining: the already-fitted models saved by 04_train_benchmark.py
are loaded and simply re-scored.
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_protocols import get_feature_columns
from plot_style import PROPERTY_COLOR, clean_label
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = f"{BASE_DIR}/data"
MODELS_DIR = f"{BASE_DIR}/models"
FIG_DIR = f"{BASE_DIR}/figures"
TABLES_DIR = f"{BASE_DIR}/tables"
os.makedirs(TABLES_DIR, exist_ok=True)

khazana = pd.read_csv(f"{DATA_DIR}/khazana_dataset.csv")

PROPERTIES = {
    "dielectric_total": {
        "khazana_col": "dielectric_total",
        "external_path": f"{DATA_DIR}/dielectric_independent_dataset.csv",
        "external_col": "exp_dielectric_constant",
        "best_model": "SVR_Linear",
        "unit": "",
    },
    "refractive_index": {
        "khazana_col": "refractive_index_derived",
        "external_path": f"{DATA_DIR}/refractive_index_independent_dataset.csv",
        "external_col": "exp_refractive_index",
        "best_model": "KernelRidge_RBF",
        "unit": "",
    },
    "bandgap_hse06": {
        "khazana_col": "bandgap_hse06_eV",
        "external_path": f"{DATA_DIR}/openpoly_dataset.csv",
        "external_col": "bandgap_eV",
        "best_model": "KernelRidge_RBF",
        "unit": "eV",
    },
}

fig, ax = plt.subplots(figsize=(7.5, 6))
summary_rows = []

for prop_name, cfg in PROPERTIES.items():
    mask = khazana[cfg["khazana_col"]].notna()
    feat_cols = get_feature_columns(khazana.loc[mask].reset_index(drop=True), "composition_only")

    ext = pd.read_csv(cfg["external_path"])
    ext_valid = ext[cfg["external_col"]].notna() & ext["khazana_element_set_match"].fillna(False)
    ext_sub = ext.loc[ext_valid].reset_index(drop=True)

    missing = set(feat_cols) - set(ext_sub.columns)
    if missing:
        raise RuntimeError(f"{prop_name}: external set missing {len(missing)} feature columns")

    models_fitted = joblib.load(f"{MODELS_DIR}/{prop_name}_composition_only_models.joblib")
    model = models_fitted[cfg["best_model"]]

    X_ext = ext_sub[feat_cols]
    y_ext = ext_sub[cfg["external_col"]].to_numpy()
    pred = model.predict(X_ext)
    abs_err = np.abs(y_ext - pred)

    x = np.sort(abs_err)
    y = np.arange(1, len(x) + 1) / len(x) * 100
    unit_str = f" {cfg['unit']}" if cfg["unit"] else ""
    label = f"{clean_label(prop_name)} ({clean_label(cfg['best_model'])})"
    ax.plot(x, y, color=PROPERTY_COLOR[prop_name], lw=2, label=label)

    p70, p90 = np.percentile(abs_err, 70), np.percentile(abs_err, 90)
    summary_rows.append({"property": prop_name, "best_model": cfg["best_model"], "n": len(abs_err),
                          "p70_abs_err": p70, "p90_abs_err": p90, "max_abs_err": abs_err.max()})
    print(f"{prop_name} ({cfg['best_model']}, n={len(abs_err)}): 70th pct abs err={p70:.3g}{unit_str}, "
          f"90th pct abs err={p90:.3g}{unit_str}")

ax.set_xlabel("Absolute error threshold")
ax.set_ylabel("Cumulative percent of real-test-set predictions below threshold")
ax.set_title("Cumulative error-frequency, best external model per property\n(all_element_set_match tier)")
for ref in [70, 90]:
    ax.axhline(ref, color="#474747", lw=0.8, ls=":")
ax.legend(frameon=True, edgecolor="black", fancybox=False, fontsize=9.5, loc="lower right")
fig.tight_layout()
right = ax.get_xlim()[1]
for ref in [70, 90]:
    ax.text(right * 0.995, ref, f"{ref}%", fontsize=8.5, color="#474747", va="bottom", ha="right")
fig.savefig(f"{FIG_DIR}/fig29_cumulative_error.png", dpi=280, bbox_inches="tight")
print("saved figures/fig29_cumulative_error.png")

pd.DataFrame(summary_rows).to_csv(f"{TABLES_DIR}/cumulative_error_summary.csv", index=False)
print("saved tables/cumulative_error_summary.csv")
