"""
Standalone rerun of just the literature-source-holdout protocol from
05_full_analysis_suite.py step 18, after fixing a value_counts()
descending-sort bug (it was accumulating the MOST common sources into
the cumulative sum first, so the "rarest 20%" selection was actually
picking from the most common end and often returned an empty or
oversized test set). Merges the fixed rows into the existing
tables/additional_splitting_protocols.csv rather than re-running the
whole analysis suite.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_protocols import build_model_zoo, get_feature_columns
from metrics_full import full_metrics

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = f"{BASE_DIR}/data"
TABLES_DIR = f"{BASE_DIR}/tables"
BEST_MODEL_NAME = "XGBoost"

PROPERTIES = {
    "dielectric_total": "dielectric_total",
    "refractive_index": "refractive_index_derived",
    "bandgap_hse06": "bandgap_hse06_eV",
    "atomization_energy": "atomization_energy_eV_per_atom",
}

khazana = pd.read_csv(f"{DATA_DIR}/khazana_dataset.csv")

new_rows = []
for prop_name, y_col in PROPERTIES.items():
    mask = khazana[y_col].notna()
    df = khazana.loc[mask].reset_index(drop=True)
    feat_cols = get_feature_columns(df, "composition_only")
    X, y = df[feat_cols], df[y_col]

    src_counts = df["source"].value_counts().sort_values(ascending=True)  # rarest sources first
    rare_sources = src_counts[src_counts.cumsum() <= 0.2 * len(df)].index
    test_mask = df["source"].isin(rare_sources)
    n_sources_held_out = len(rare_sources)

    if test_mask.sum() < 10 or (~test_mask).sum() < 10:
        print(f"{prop_name}: still too small after fix (n_test={test_mask.sum()}, n_sources={n_sources_held_out}) — "
              f"falling back to a fixed-source-count rule (hold out the 8 rarest sources)")
        rare_sources = src_counts.index[:8]
        test_mask = df["source"].isin(rare_sources)
        n_sources_held_out = len(rare_sources)

    model = clone(build_model_zoo()[BEST_MODEL_NAME]).fit(X[~test_mask], y[~test_mask])
    mae = full_metrics(y[test_mask].to_numpy(), model.predict(X[test_mask]))["MAE"]
    new_rows.append({"property": prop_name, "protocol": "literature_source_holdout", "MAE": mae,
                      "n_test": int(test_mask.sum()), "n_sources_held_out": n_sources_held_out})
    print(f"{prop_name}: literature_source_holdout MAE={mae:.4g} (n_test={test_mask.sum()}, "
          f"{n_sources_held_out} sources held out)")

existing = pd.read_csv(f"{TABLES_DIR}/additional_splitting_protocols.csv")
existing = existing[existing["protocol"] != "literature_source_holdout"]
combined = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
combined.to_csv(f"{TABLES_DIR}/additional_splitting_protocols.csv", index=False)
print("\nUpdated tables/additional_splitting_protocols.csv")
