"""
Computes additional raw per-point / per-model data needed for the
expanded figure set (Taylor diagram, SHAP beeswarm, per-source bias
calibration, influence-cleaning refit, feature correlation) that is not
already saved by scripts 04/05. This refits several models from scratch
and can take a while to run.
"""
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_protocols import build_model_zoo, get_feature_columns, group_kfold_oof_predict
from metrics_full import full_metrics

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = f"{BASE_DIR}/data"
TABLES_DIR = f"{BASE_DIR}/tables"

PROPERTIES = {
    "dielectric_total": {"khazana_col": "dielectric_total",
                          "external_path": f"{DATA_DIR}/dielectric_independent_dataset.csv",
                          "external_col": "exp_dielectric_constant"},
    "refractive_index": {"khazana_col": "refractive_index_derived",
                          "external_path": f"{DATA_DIR}/refractive_index_independent_dataset.csv",
                          "external_col": "exp_refractive_index"},
    "bandgap_hse06": {"khazana_col": "bandgap_hse06_eV",
                       "external_path": f"{DATA_DIR}/openpoly_dataset.csv",
                       "external_col": "bandgap_eV"},
    "atomization_energy": {"khazana_col": "atomization_energy_eV_per_atom",
                            "external_path": None, "external_col": None},
}

khazana = pd.read_csv(f"{DATA_DIR}/khazana_dataset.csv")

# =====================================================================
# 1. Taylor-diagram stats: in-distribution OOF correlation + std, all 16 models
# =====================================================================
print("=== 1. Taylor diagram stats (all 16 models, OOF) ===")
taylor_rows = []
for prop_name, cfg in PROPERTIES.items():
    y_col = cfg["khazana_col"]
    mask = khazana[y_col].notna()
    df = khazana.loc[mask].reset_index(drop=True)
    feat_cols = get_feature_columns(df, "composition_only")
    X, y = df[feat_cols], df[y_col]
    groups = df["formula_structural"]
    ref_std = y.std()

    zoo = build_model_zoo()
    for model_name, model in zoo.items():
        oof, _ = group_kfold_oof_predict(lambda m=model: clone(m), X, y, groups, n_splits=5)
        valid = ~np.isnan(oof)
        corr = np.corrcoef(y[valid], oof[valid])[0, 1]
        std_pred = oof[valid].std()
        taylor_rows.append({"property": prop_name, "model": model_name, "correlation": corr,
                             "std_pred": std_pred, "std_ref": ref_std})
    print(f"  {prop_name}: done ({len(zoo)} models)")

pd.DataFrame(taylor_rows).to_csv(f"{TABLES_DIR}/taylor_diagram_stats.csv", index=False)

# =====================================================================
# 2. Full SHAP value arrays (for beeswarm), headline model (XGBoost)
# =====================================================================
print("\n=== 2. Full SHAP arrays for beeswarm ===")
import shap
shap_store = {}
for prop_name, cfg in PROPERTIES.items():
    y_col = cfg["khazana_col"]
    mask = khazana[y_col].notna()
    df = khazana.loc[mask].reset_index(drop=True)
    feat_cols = get_feature_columns(df, "composition_only")
    X, y = df[feat_cols], df[y_col]
    model = clone(build_model_zoo()["XGBoost"]).fit(X, y)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    shap_store[prop_name] = {"shap_values": shap_values, "X": X.values, "feat_cols": feat_cols}
    print(f"  {prop_name}: SHAP matrix {shap_values.shape}")
joblib.dump(shap_store, f"{DATA_DIR}/shap_value_arrays.joblib")

# =====================================================================
# 3. Feature correlation matrices (top-15 Random-Forest-ranked features per property)
# =====================================================================
print("\n=== 3. Feature correlation matrices ===")
from sklearn.ensemble import RandomForestRegressor
corr_store = {}
for prop_name, cfg in PROPERTIES.items():
    y_col = cfg["khazana_col"]
    mask = khazana[y_col].notna()
    df = khazana.loc[mask].reset_index(drop=True)
    feat_cols = get_feature_columns(df, "composition_only")
    X, y = df[feat_cols], df[y_col]
    rf = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1).fit(X, y)
    top15_idx = np.argsort(rf.feature_importances_)[::-1][:15]
    top15_feats = [feat_cols[i] for i in top15_idx]
    corr_mat = X[top15_feats].corr().values
    corr_store[prop_name] = {"features": top15_feats, "corr": corr_mat}
joblib.dump(corr_store, f"{DATA_DIR}/feature_correlation_matrices.joblib")
print("  done")

# =====================================================================
# 4. Per-source bias before/after a simple offset calibration (external sets)
# =====================================================================
print("\n=== 4. Per-source bias before/after offset calibration ===")
bias_rows = []
for prop_name, cfg in PROPERTIES.items():
    if cfg["external_path"] is None:
        continue
    y_col = cfg["khazana_col"]
    mask = khazana[y_col].notna()
    df = khazana.loc[mask].reset_index(drop=True)
    feat_cols = get_feature_columns(df, "composition_only")
    model = clone(build_model_zoo()["XGBoost"]).fit(df[feat_cols], df[y_col])

    ext = pd.read_csv(cfg["external_path"])
    ext_col = cfg["external_col"]
    ext_valid = ext[ext_col].notna() & ext.get("khazana_element_set_match", pd.Series([True] * len(ext))).fillna(False)
    ext_sub = ext.loc[ext_valid].copy()
    pred = model.predict(ext_sub[feat_cols])
    ext_sub["_pred"] = pred
    ext_sub["_bias"] = ext_sub[ext_col] - pred

    # "source" grouping: for the two independent experimental datasets, use polymer class if present,
    # else bucket by near-exact-stoichiometry tier as the best available grouping
    group_col = "set" if "set" in ext_sub.columns else "khazana_near_exact_stoichiometry"
    for grp, sub in ext_sub.groupby(group_col):
        if len(sub) < 3:
            continue
        raw_bias = sub["_bias"].mean()
        corrected_pred = sub["_pred"] + raw_bias  # per-group offset correction
        corrected_mae = np.abs(sub[ext_col] - corrected_pred).mean()
        raw_mae = np.abs(sub["_bias"]).mean()
        bias_rows.append({"property": prop_name, "group": str(grp), "n": len(sub),
                           "raw_mean_bias": raw_bias, "raw_MAE": raw_mae, "offset_corrected_MAE": corrected_mae})
pd.DataFrame(bias_rows).to_csv(f"{TABLES_DIR}/per_source_bias_calibration.csv", index=False)
print("  done")

# =====================================================================
# 5. Influence-cleaning refit: remove top-1% Cook's-distance Khazana rows, refit, compare
# =====================================================================
print("\n=== 5. Influence-cleaning refit comparison ===")
refit_rows = []
for prop_name, cfg in PROPERTIES.items():
    y_col = cfg["khazana_col"]
    mask = khazana[y_col].notna()
    df = khazana.loc[mask].reset_index(drop=True)
    feat_cols = get_feature_columns(df, "composition_only")
    X, y = df[feat_cols], df[y_col]
    groups = df["formula_structural"]

    Xs = StandardScaler().fit_transform(X)
    lr = LinearRegression().fit(Xs, y)
    resid = y.to_numpy() - lr.predict(Xs)
    XtX_inv = np.linalg.pinv(Xs.T @ Xs)
    h = np.einsum("ij,jk,ik->i", Xs, XtX_inv, Xs)
    p = Xs.shape[1]
    mse = np.mean(resid ** 2)
    cooks_d = (resid ** 2 / (p * mse)) * (h / (1 - h) ** 2)
    n_remove = max(1, int(0.01 * len(df)))
    remove_idx = np.argsort(cooks_d)[::-1][:n_remove]
    keep_mask = np.ones(len(df), dtype=bool)
    keep_mask[remove_idx] = False

    oof_before, _ = group_kfold_oof_predict(lambda: clone(build_model_zoo()["XGBoost"]), X, y, groups, n_splits=5)
    mae_before = full_metrics(y[~np.isnan(oof_before)], oof_before[~np.isnan(oof_before)])["MAE"]

    X2, y2, groups2 = X[keep_mask], y[keep_mask], groups[keep_mask]
    oof_after, _ = group_kfold_oof_predict(lambda: clone(build_model_zoo()["XGBoost"]), X2, y2, groups2, n_splits=5)
    mae_after = full_metrics(y2[~np.isnan(oof_after)], oof_after[~np.isnan(oof_after)])["MAE"]

    refit_rows.append({"property": prop_name, "n_removed": n_remove, "MAE_before": mae_before, "MAE_after": mae_after,
                        "pct_change": (mae_after - mae_before) / mae_before * 100})
    print(f"  {prop_name}: MAE {mae_before:.4g} -> {mae_after:.4g} after removing {n_remove} influential rows")
pd.DataFrame(refit_rows).to_csv(f"{TABLES_DIR}/influence_cleaning_refit.csv", index=False)

# =====================================================================
# 6. Dataset composition counts (Khazana vs externals, by source/class)
# =====================================================================
print("\n=== 6. Dataset composition counts ===")
comp_rows = []
for prop_name, cfg in PROPERTIES.items():
    y_col = cfg["khazana_col"]
    mask = khazana[y_col].notna()
    n_khazana = mask.sum()
    comp_rows.append({"property": prop_name, "dataset": "Khazana (DFT training)", "n": int(n_khazana)})
    if cfg["external_path"]:
        ext = pd.read_csv(cfg["external_path"])
        ext_col = cfg["external_col"]
        ext_valid = ext[ext_col].notna() & ext.get("khazana_element_set_match", pd.Series([True] * len(ext))).fillna(False)
        comp_rows.append({"property": prop_name, "dataset": "External (real measured)", "n": int(ext_valid.sum())})
pd.DataFrame(comp_rows).to_csv(f"{TABLES_DIR}/dataset_composition.csv", index=False)
print("  done")

print("\nAll extended raw data saved to tables/ and data/.")
