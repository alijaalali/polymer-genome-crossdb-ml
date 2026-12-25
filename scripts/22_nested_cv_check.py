"""
Nested cross-validation check for fixed hyperparameters: real nested grouped cross-validation for the
single best in-distribution model per property (by MAE), comparing its
honest nested-CV MAE against the fixed-hyperparameter MAE already
reported throughout the rest of the paper. A small, explicit grid is
searched in an inner GroupKFold loop, nested inside the same outer
GroupKFold-5 split already used everywhere else in this benchmark. The
remaining fifteen model families per property keep their fixed,
explicitly documented hyperparameters (Supporting Information Table S1);
this script exists to check whether that fixed-configuration choice
materially understates or overstates accuracy for the best-performing
model specifically.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_protocols import build_model_zoo, get_feature_columns
from metrics_full import full_metrics

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_DIR = BASE_DIR
DATA_DIR = f"{PAPER_DIR}/data"

PROPERTIES = {
    "dielectric_total": ("dielectric_total", "SVR_RBF"),
    "refractive_index": ("refractive_index_derived", "GaussianProcess"),
    "bandgap_hse06": ("bandgap_hse06_eV", "SVR_RBF"),
    "atomization_energy": ("atomization_energy_eV_per_atom", "GaussianProcess"),
}

GRIDS = {
    "SVR_RBF": [{"model__C": c, "model__epsilon": e}
                for c in [1.0, 10.0, 50.0] for e in [0.02, 0.05, 0.1]],
    "GaussianProcess": [{"model__alpha": a} for a in [1e-10, 1e-5, 1e-2]],
}

khazana = pd.read_csv(f"{DATA_DIR}/khazana_dataset.csv")
zoo = build_model_zoo()

rows = []
for prop_name, (y_col, model_name) in PROPERTIES.items():
    mask = khazana[y_col].notna()
    df = khazana.loc[mask].reset_index(drop=True)
    feat_cols = get_feature_columns(df, "composition_only")
    X, y = df[feat_cols], df[y_col]
    groups = df["formula_structural"]

    outer = GroupKFold(n_splits=5)
    nested_oof = np.full(len(y), np.nan)
    fixed_oof = np.full(len(y), np.nan)
    grid = GRIDS[model_name]

    for tr_idx, te_idx in outer.split(X, y, groups):
        X_tr, y_tr, g_tr = X.iloc[tr_idx], y.iloc[tr_idx], groups.iloc[tr_idx]
        X_te, y_te = X.iloc[te_idx], y.iloc[te_idx]

        fixed_model = clone(zoo[model_name]).fit(X_tr, y_tr)
        fixed_oof[te_idx] = fixed_model.predict(X_te)

        inner = GroupKFold(n_splits=3)
        best_params, best_score = None, np.inf
        for params in grid:
            inner_errs = []
            for itr, ite in inner.split(X_tr, y_tr, g_tr):
                m = clone(zoo[model_name])
                m.set_params(**params)
                m.fit(X_tr.iloc[itr], y_tr.iloc[itr])
                pred = m.predict(X_tr.iloc[ite])
                inner_errs.append(np.mean(np.abs(y_tr.iloc[ite].to_numpy() - pred)))
            score = np.mean(inner_errs)
            if score < best_score:
                best_score, best_params = score, params

        best_model = clone(zoo[model_name])
        best_model.set_params(**best_params)
        best_model.fit(X_tr, y_tr)
        nested_oof[te_idx] = best_model.predict(X_te)

    fixed_mae = full_metrics(y.to_numpy(), fixed_oof)["MAE"]
    nested_mae = full_metrics(y.to_numpy(), nested_oof)["MAE"]
    rows.append({"property": prop_name, "model": model_name,
                 "fixed_config_MAE": fixed_mae, "nested_cv_MAE": nested_mae,
                 "pct_change": (nested_mae - fixed_mae) / fixed_mae * 100})
    print(f"{prop_name} ({model_name}): fixed={fixed_mae:.4f} nested={nested_mae:.4f}")

pd.DataFrame(rows).to_csv(f"{DATA_DIR}/table_nested_cv_comparison.csv", index=False)
print("Saved table_nested_cv_comparison.csv")
