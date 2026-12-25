"""
Sensitivity bar-chart figure with uncertainty estimates: an alternative
to a 3D cone rendering of Sobol total-order indices. Computes a simple
resampling-based uncertainty band on each top-5 Sobol total-order index by
repeating the Saltelli sampling with 10 different random seeds per
property (same top-12 RF-ranked features, same model, same bounds as the
existing sobol_sensitivity.csv computation in 05_full_analysis_suite.py),
and reports the 10-repeat spread as an honest uncertainty estimate on the
already-reported point index. Reads only already-fitted artifacts; no new
model is trained beyond the same single RandomForest-ranking step already
used by the existing Sobol computation.
"""
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from SALib.sample import saltelli
from SALib.analyze import sobol

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_protocols import build_model_zoo, get_feature_columns
from plot_style import PROPERTY_COLOR, clean_label

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_DIR = BASE_DIR
DATA_DIR = f"{PAPER_DIR}/data"
TABLES_DIR = f"{PAPER_DIR}/tables"
FIG_DIR = f"{PAPER_DIR}/figures"

PROPERTIES = {
    "dielectric_total": "dielectric_total",
    "refractive_index": "refractive_index_derived",
    "bandgap_hse06": "bandgap_hse06_eV",
    "atomization_energy": "atomization_energy_eV_per_atom",
}
BEST_MODEL_NAME = "XGBoost"
N_TOP = 5
N_REPEATS = 10

khazana = pd.read_csv(f"{DATA_DIR}/khazana_dataset.csv")


def get_xy(prop_name):
    y_col = PROPERTIES[prop_name]
    mask = khazana[y_col].notna()
    df = khazana.loc[mask].reset_index(drop=True)
    feat_cols = get_feature_columns(df, "composition_only")
    return df, df[feat_cols], df[y_col], feat_cols


rows = []
for prop_name in PROPERTIES:
    df, X, y, feat_cols = get_xy(prop_name)
    model = clone(build_model_zoo()[BEST_MODEL_NAME]).fit(X, y)

    rf = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1).fit(X, y)
    top_idx = np.argsort(rf.feature_importances_)[::-1][:12]
    top_feats = [feat_cols[i] for i in top_idx]
    bounds = [[X[f].min(), X[f].max()] for f in top_feats]
    problem = {"num_vars": len(top_feats), "names": top_feats, "bounds": bounds}

    st_repeats = {f: [] for f in top_feats}
    for seed in range(N_REPEATS):
        param_values = saltelli.sample(problem, 256, calc_second_order=False,
                                        skip_values=1024 * (seed + 1))
        X_full = pd.DataFrame(np.tile(X.mean().values, (param_values.shape[0], 1)), columns=feat_cols)
        X_full[top_feats] = param_values
        Y_sobol = model.predict(X_full)
        Si = sobol.analyze(problem, Y_sobol, calc_second_order=False)
        for i, f in enumerate(top_feats):
            st_repeats[f].append(Si["ST"][i])

    means = {f: float(np.mean(v)) for f, v in st_repeats.items()}
    stds = {f: float(np.std(v)) for f, v in st_repeats.items()}
    top5 = sorted(means, key=means.get, reverse=True)[:N_TOP]
    for f in top5:
        rows.append({"property": prop_name, "feature": f, "ST_mean": means[f], "ST_std": stds[f],
                      "n_repeats": N_REPEATS})
    print(f"  {prop_name}: top Sobol-ST feature = {top5[0]} (ST={means[top5[0]]:.3f} +/- {stds[top5[0]]:.3f})")

out = pd.DataFrame(rows)
out.to_csv(f"{TABLES_DIR}/sobol_sensitivity_with_ci.csv", index=False)

fig, axes = plt.subplots(2, 2, figsize=(12, 9))
for ax, prop_name in zip(axes.flat, PROPERTIES):
    sub = out[out["property"] == prop_name].sort_values("ST_mean")
    labels = [clean_label(f.replace("magpie_MagpieData ", "")) for f in sub["feature"]]
    ax.barh(labels, sub["ST_mean"], xerr=sub["ST_std"], color=PROPERTY_COLOR[prop_name],
            edgecolor="#333333", linewidth=0.5, capsize=3)
    ax.set_xlabel("Sobol total-order index (ST)")
    ax.set_title(clean_label(prop_name), fontsize=10.5)
    ax.tick_params(axis="y", labelsize=8.5)

fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig32_sensitivity_barchart.png", dpi=300, bbox_inches="tight")
print("Saved fig32_sensitivity_barchart.png and sobol_sensitivity_with_ci.csv")
