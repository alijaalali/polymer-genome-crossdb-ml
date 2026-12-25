"""
29_attribution_fold_stability.py -- Attribution stability across composition-grouped cross-validation folds.
For two representative model families already in the benchmark
(RandomForest, XGBoost), fits each fold's own training-split model (same
GroupKFold-5 split used everywhere else in this benchmark) and computes
its own top-5 feature-importance ranking (model's native feature
importances), then compares every fold's top-5 list against the
full-data top-5 list (fit on all 1,073 rows) to report real fold-to-fold
overlap, not an assumed stable ranking.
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

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_DIR = BASE_DIR
DATA_DIR = f"{PAPER_DIR}/data"

PROPERTIES = {
    "dielectric_total": "dielectric_total",
    "refractive_index": "refractive_index_derived",
    "bandgap_hse06": "bandgap_hse06_eV",
    "atomization_energy": "atomization_energy_eV_per_atom",
}
MODELS = ["RandomForest", "XGBoost"]
N_TOP = 5

khazana = pd.read_csv(f"{DATA_DIR}/khazana_dataset.csv")
zoo = build_model_zoo()


def native_importance(model, feat_cols):
    if hasattr(model, "feature_importances_"):
        return dict(zip(feat_cols, model.feature_importances_))
    return dict(zip(feat_cols, np.zeros(len(feat_cols))))


rows = []
for prop_name, y_col in PROPERTIES.items():
    mask = khazana[y_col].notna()
    df = khazana.loc[mask].reset_index(drop=True)
    feat_cols = get_feature_columns(df, "composition_only")
    X, y = df[feat_cols], df[y_col]
    groups = df["formula_structural"]

    for model_name in MODELS:
        full_model = clone(zoo[model_name]).fit(X, y)
        full_imp = native_importance(full_model.named_steps["model"] if hasattr(full_model, "named_steps") else full_model, feat_cols)
        full_top5 = set(sorted(full_imp, key=full_imp.get, reverse=True)[:N_TOP])

        gkf = GroupKFold(n_splits=5)
        overlaps = []
        fold_top5_sets = []
        for tr_idx, _ in gkf.split(X, y, groups):
            X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
            fold_model = clone(zoo[model_name]).fit(X_tr, y_tr)
            inner = fold_model.named_steps["model"] if hasattr(fold_model, "named_steps") else fold_model
            fold_imp = native_importance(inner, feat_cols)
            fold_top5 = set(sorted(fold_imp, key=fold_imp.get, reverse=True)[:N_TOP])
            fold_top5_sets.append(fold_top5)
            overlaps.append(len(fold_top5 & full_top5))

        pairwise_overlaps = []
        for i in range(len(fold_top5_sets)):
            for j in range(i + 1, len(fold_top5_sets)):
                pairwise_overlaps.append(len(fold_top5_sets[i] & fold_top5_sets[j]))

        rows.append({
            "property": prop_name,
            "model": model_name,
            "mean_overlap_with_full_data_top5": float(np.mean(overlaps)),
            "min_overlap_with_full_data_top5": int(np.min(overlaps)),
            "max_overlap_with_full_data_top5": int(np.max(overlaps)),
            "mean_pairwise_fold_overlap": float(np.mean(pairwise_overlaps)),
            "n_folds": 5,
        })
        print(f"{prop_name} ({model_name}): mean overlap with full-data top-5 = "
              f"{np.mean(overlaps):.2f}/5, mean pairwise fold-fold overlap = {np.mean(pairwise_overlaps):.2f}/5")

out = pd.DataFrame(rows)
out.to_csv(f"{DATA_DIR}/table_attribution_fold_stability.csv", index=False)
print("Saved table_attribution_fold_stability.csv")
