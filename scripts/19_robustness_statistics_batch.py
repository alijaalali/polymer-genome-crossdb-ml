"""
Robustness/statistics batch: per-algorithm transferability,
rank-correlation/calibration battery (2.5), held-out offset calibration (2.5 tail),
leave-one-source-out + source-balanced error (4.4), applicability-domain completion
(4.5), external baselines (4.7), uncertainty-quantification internal/external split
(4.2), attribution-method agreement/stability (4.3).
"""
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, kendalltau
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_protocols import build_model_zoo, get_feature_columns, group_kfold_oof_predict, cluster_bootstrap_indices
from metrics_full import full_metrics

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_DIR = BASE_DIR
DATA_DIR = f"{PAPER_DIR}/data"
MODELS_DIR = f"{PAPER_DIR}/models"
TABLES_DIR = f"{PAPER_DIR}/tables"

RNG = np.random.default_rng(7)

PROPERTIES = {
    "dielectric_total": {"khazana_col": "dielectric_total",
                          "external_path": f"{DATA_DIR}/dielectric_independent_dataset.csv",
                          "external_col": "exp_dielectric_constant", "external_name": "ACS_Mater_Au_2024"},
    "refractive_index": {"khazana_col": "refractive_index_derived",
                          "external_path": f"{DATA_DIR}/refractive_index_independent_dataset.csv",
                          "external_col": "exp_refractive_index", "external_name": "Molecules_2020"},
    "bandgap_hse06": {"khazana_col": "bandgap_hse06_eV",
                       "external_path": f"{DATA_DIR}/openpoly_dataset.csv",
                       "external_col": "bandgap_eV", "external_name": "OpenPoly"},
    "atomization_energy": {"khazana_col": "atomization_energy_eV_per_atom",
                            "external_path": None, "external_col": None, "external_name": None},
}

khazana = pd.read_csv(f"{DATA_DIR}/khazana_dataset.csv")


def get_xy(prop_name, feat_group="composition_only"):
    cfg = PROPERTIES[prop_name]
    y_col = cfg["khazana_col"]
    mask = khazana[y_col].notna()
    df = khazana.loc[mask].reset_index(drop=True)
    feat_cols = get_feature_columns(df, feat_group)
    return df, df[feat_cols], df[y_col], feat_cols


def get_external(prop_name):
    cfg = PROPERTIES[prop_name]
    if cfg["external_path"] is None:
        return None, None
    ext = pd.read_csv(cfg["external_path"])
    ext_valid = ext[cfg["external_col"]].notna() & ext.get(
        "khazana_element_set_match", pd.Series([True] * len(ext))).fillna(False)
    return ext.loc[ext_valid].reset_index(drop=True), cfg


# =====================================================================
# Task 1: per-algorithm transferability table
# =====================================================================
print("=== Task 1: per-algorithm transferability ===")
id_metrics = pd.read_csv(f"{DATA_DIR}/results_in_distribution_metrics.csv")
ood_metrics = pd.read_csv(f"{DATA_DIR}/results_ood_zeroshot_metrics.csv")

id_sub = id_metrics[(id_metrics["feature_group"] == "composition_only") &
                     (id_metrics["protocol"] == "in_distribution_groupkfold")][["property", "model", "MAE", "R2"]]
id_sub = id_sub.rename(columns={"MAE": "internal_MAE", "R2": "internal_R2"})

ood_sub = ood_metrics[ood_metrics["overlap_tier"] == "all_element_set_match"][
    ["property", "model", "MAE", "R2", "external_source", "n"]]
ood_sub = ood_sub.rename(columns={"MAE": "external_MAE", "R2": "external_R2"})

transfer = id_sub.merge(ood_sub, on=["property", "model"], how="inner")
transfer["deterioration_ratio_MAE"] = transfer["external_MAE"] / transfer["internal_MAE"]
transfer = transfer.sort_values(["property", "deterioration_ratio_MAE"])
transfer.to_csv(f"{DATA_DIR}/table_per_model_transferability.csv", index=False)
print(transfer.groupby("property")["deterioration_ratio_MAE"].agg(["min", "max", "mean"]))

# =====================================================================
# Task 2: rank-correlation / calibration-skill battery
# =====================================================================
print("\n=== Task 2: rank-correlation / calibration battery ===")
rank_rows = []
for prop_name, cfg in PROPERTIES.items():
    ext_sub, cfg2 = get_external(prop_name)
    if ext_sub is None:
        continue
    df, X_tr, y_tr, feat_cols = get_xy(prop_name)
    ext_feat_cols = [c for c in feat_cols if c in ext_sub.columns]
    if set(ext_feat_cols) != set(feat_cols):
        print(f"  {prop_name}: missing magpie cols in external set, skip")
        continue
    X_ext = ext_sub[feat_cols]
    y_ext = ext_sub[cfg["external_col"]].to_numpy()
    naive_pred = np.full(len(y_ext), y_tr.mean())
    naive_mae = np.mean(np.abs(y_ext - naive_pred))

    zoo = build_model_zoo()
    for model_name, model in zoo.items():
        m = clone(model).fit(X_tr, y_tr)
        pred = m.predict(X_ext)
        pear_r, _ = pearsonr(y_ext, pred)
        spear_r, _ = spearmanr(y_ext, pred)
        kend_t, _ = kendalltau(y_ext, pred)
        bias = np.mean(pred - y_ext)
        lr = LinearRegression().fit(pred.reshape(-1, 1), y_ext)
        slope, intercept = float(lr.coef_[0]), float(lr.intercept_)
        mae = np.mean(np.abs(y_ext - pred))
        rmse = np.sqrt(np.mean((y_ext - pred) ** 2))
        rank_rows.append({
            "property": prop_name, "model": model_name, "n": len(y_ext),
            "pearson_r": pear_r, "spearman_rho": spear_r, "kendall_tau": kend_t,
            "mean_signed_bias": bias, "calibration_slope": slope, "calibration_intercept": intercept,
            "MAE": mae, "RMSE": rmse, "naive_baseline_MAE": naive_mae,
            "baseline_relative_skill_MAE_ratio": mae / naive_mae,
        })
    print(f"  {prop_name}: done ({len(zoo)} models)")

rank_df = pd.DataFrame(rank_rows)
rank_df.to_csv(f"{DATA_DIR}/table_rank_correlation_calibration.csv", index=False)
print(rank_df.groupby("property")[["spearman_rho", "baseline_relative_skill_MAE_ratio"]].mean())

# =====================================================================
# Task 3: held-out offset-calibration (fix fit/eval leakage)
# =====================================================================
print("\n=== Task 3: held-out offset calibration ===")
calib_rows = []
for prop_name, cfg in PROPERTIES.items():
    ext_sub, _ = get_external(prop_name)
    if ext_sub is None:
        continue
    df, X_tr, y_tr, feat_cols = get_xy(prop_name)
    model = clone(build_model_zoo()["XGBoost"]).fit(X_tr, y_tr)
    ext_sub = ext_sub.copy()
    ext_sub["_pred"] = model.predict(ext_sub[feat_cols])
    ext_sub["_bias"] = ext_sub[cfg["external_col"]] - ext_sub["_pred"]
    group_col = "set" if "set" in ext_sub.columns else "khazana_near_exact_stoichiometry"

    for grp, sub in ext_sub.groupby(group_col):
        n = len(sub)
        if n < 3:
            continue
        raw_mae_full = sub["_bias"].abs().mean()
        insample_bias = sub["_bias"].mean()
        insample_corrected_mae = (sub[cfg["external_col"]] - (sub["_pred"] + insample_bias)).abs().mean()

        idx = sub.index.to_numpy()
        heldout_errs_raw, heldout_errs_corr = [], []
        if n < 6:
            for i in range(n):
                calib_idx = np.delete(idx, i)
                test_idx = idx[i:i + 1]
                b = sub.loc[calib_idx, "_bias"].mean()
                raw_e = sub.loc[test_idx, "_bias"].abs().values[0]
                corr_e = abs(sub.loc[test_idx, cfg["external_col"]].values[0] - (sub.loc[test_idx, "_pred"].values[0] + b))
                heldout_errs_raw.append(raw_e)
                heldout_errs_corr.append(corr_e)
        else:
            rng_local = np.random.default_rng(0)
            shuffled = rng_local.permutation(idx)
            half = len(shuffled) // 2
            calib_idx, test_idx = shuffled[:half], shuffled[half:]
            b = sub.loc[calib_idx, "_bias"].mean()
            heldout_errs_raw = sub.loc[test_idx, "_bias"].abs().tolist()
            heldout_errs_corr = (sub.loc[test_idx, cfg["external_col"]] - (sub.loc[test_idx, "_pred"] + b)).abs().tolist()

        calib_rows.append({
            "property": prop_name, "group": str(grp), "n": n,
            "insample_raw_MAE": raw_mae_full, "insample_offset_corrected_MAE": insample_corrected_mae,
            "heldout_raw_MAE": float(np.mean(heldout_errs_raw)), "heldout_offset_corrected_MAE": float(np.mean(heldout_errs_corr)),
            "heldout_n_eval": len(heldout_errs_raw),
        })
pd.DataFrame(calib_rows).to_csv(f"{DATA_DIR}/per_source_bias_calibration_heldout.csv", index=False)
print(pd.DataFrame(calib_rows))

# =====================================================================
# Task 4: leave-one-major-source-out + source-balanced error
# =====================================================================
print("\n=== Task 4: leave-one-major-source-out + source-balanced error ===")
loso_rows = []
balanced_rows = []
oof_cache = {}
for prop_name in PROPERTIES:
    df, X, y, feat_cols = get_xy(prop_name)
    src_counts = df["source"].value_counts()
    qualifying = [s for s in src_counts.index if src_counts[s] >= 10][:2]
    for src in qualifying:
        test_mask = (df["source"] == src).to_numpy()
        if test_mask.sum() < 10 or (~test_mask).sum() < 10:
            continue
        for model_name in ["XGBoost", "RandomForest"]:
            m = clone(build_model_zoo()[model_name]).fit(X[~test_mask], y[~test_mask])
            pred = m.predict(X[test_mask])
            mt = full_metrics(y[test_mask].to_numpy(), pred)
            loso_rows.append({"property": prop_name, "held_out_source": src, "n_held_out": int(test_mask.sum()),
                               "model": model_name, "MAE": mt["MAE"], "R2": mt["R2"]})

    oof, _ = group_kfold_oof_predict(lambda: clone(build_model_zoo()["XGBoost"]), X, y, df["formula_structural"], n_splits=5)
    valid = ~np.isnan(oof)
    df_v = df.loc[valid].copy()
    df_v["_abs_err"] = np.abs(y[valid].to_numpy() - oof[valid])
    row_weighted_mae = df_v["_abs_err"].mean()
    per_source_mae = df_v.groupby("source")["_abs_err"].mean()
    source_balanced_mae = per_source_mae.mean()
    balanced_rows.append({"property": prop_name, "n_sources": df_v["source"].nunique(),
                           "row_weighted_MAE": row_weighted_mae, "source_balanced_MAE": source_balanced_mae,
                           "pct_diff": (source_balanced_mae - row_weighted_mae) / row_weighted_mae * 100})
    print(f"  {prop_name}: row-weighted={row_weighted_mae:.4g}, source-balanced={source_balanced_mae:.4g}")

pd.DataFrame(loso_rows).to_csv(f"{DATA_DIR}/table_leave_one_source_out.csv", index=False)
pd.DataFrame(balanced_rows).to_csv(f"{DATA_DIR}/table_source_balanced_error.csv", index=False)

# =====================================================================
# Task 5: applicability-domain completion (effective rank + NN-distance AD)
# =====================================================================
print("\n=== Task 5: applicability-domain completion ===")
rank_ad_rows = []
nn_ad_rows = []
for prop_name, cfg in PROPERTIES.items():
    df, X, y, feat_cols = get_xy(prop_name)
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    sv = np.linalg.svd(Xs, compute_uv=False)
    tol = sv.max() * max(Xs.shape) * np.finfo(Xs.dtype if hasattr(Xs, "dtype") else float).eps
    eff_rank_strict = int(np.linalg.matrix_rank(Xs))
    eff_rank_99pct = int(np.searchsorted(np.cumsum(sv ** 2) / np.sum(sv ** 2), 0.99) + 1)
    rank_ad_rows.append({"property": prop_name, "n_features": Xs.shape[1], "n_train": Xs.shape[0],
                          "effective_rank_full_tol": eff_rank_strict,
                          "effective_rank_99pct_variance": eff_rank_99pct,
                          "pinv_used_for_leverage": True})

    if cfg["external_path"] is None:
        continue
    ext_sub, _ = get_external(prop_name)
    ext_feat_cols = [c for c in feat_cols if c in ext_sub.columns]
    if set(ext_feat_cols) != set(feat_cols):
        continue
    Xe = scaler.transform(ext_sub[feat_cols])
    from scipy.spatial.distance import cdist
    d_ext_to_train = cdist(Xe, Xs).min(axis=1)
    rng_local = np.random.default_rng(1)
    sample_idx = rng_local.choice(Xs.shape[0], size=min(300, Xs.shape[0]), replace=False)
    d_train_within = cdist(Xs[sample_idx], Xs)
    np.fill_diagonal(d_train_within[:, sample_idx], np.inf) if False else None
    d_train_within_min = []
    for i, gi in enumerate(sample_idx):
        row = d_train_within[i].copy()
        row[gi] = np.inf
        d_train_within_min.append(row.min())
    d_train_within_min = np.array(d_train_within_min)

    for i in range(len(d_ext_to_train)):
        nn_ad_rows.append({"property": prop_name, "point_idx": i, "set": "external",
                            "nearest_train_distance": float(d_ext_to_train[i])})
    nn_ad_rows.append({"property": prop_name, "point_idx": -1, "set": "within_train_median_baseline",
                        "nearest_train_distance": float(np.median(d_train_within_min))})
    print(f"  {prop_name}: external median NN-dist={np.median(d_ext_to_train):.3f}, "
          f"within-train median NN-dist={np.median(d_train_within_min):.3f}")

pd.DataFrame(rank_ad_rows).to_csv(f"{DATA_DIR}/table_applicability_domain_extended.csv", index=False)
pd.DataFrame(nn_ad_rows).to_csv(f"{DATA_DIR}/table_nearest_neighbor_ad.csv", index=False)

# =====================================================================
# Task 6: external baselines
# =====================================================================
print("\n=== Task 6: external baselines ===")
baseline_rows = []
for prop_name, cfg in PROPERTIES.items():
    ext_sub, _ = get_external(prop_name)
    if ext_sub is None:
        continue
    df, X_tr, y_tr, feat_cols = get_xy(prop_name)
    ext_feat_cols = [c for c in feat_cols if c in ext_sub.columns]
    if set(ext_feat_cols) != set(feat_cols):
        continue
    X_ext = ext_sub[feat_cols].to_numpy()
    y_ext = ext_sub[cfg["external_col"]].to_numpy()
    X_tr_np = X_tr.to_numpy()
    y_tr_np = y_tr.to_numpy()

    train_mean = y_tr_np.mean()
    train_median = np.median(y_tr_np)
    scaler = StandardScaler().fit(X_tr_np)
    Xs_tr, Xs_ext = scaler.transform(X_tr_np), scaler.transform(X_ext)
    from scipy.spatial.distance import cdist
    nearest_idx = cdist(Xs_ext, Xs_tr).argmin(axis=1)
    nearest_comp_pred = y_tr_np[nearest_idx]

    for name, pred in [("training_mean_baseline", np.full(len(y_ext), train_mean)),
                        ("training_median_baseline", np.full(len(y_ext), train_median)),
                        ("nearest_composition_baseline", nearest_comp_pred)]:
        mt = full_metrics(y_ext, pred)
        baseline_rows.append({"property": prop_name, "baseline": name, "MAE": mt["MAE"], "R2": mt["R2"], "n": len(y_ext)})

    best_ml_row = ood_metrics[(ood_metrics["property"] == prop_name) &
                               (ood_metrics["overlap_tier"] == "all_element_set_match")].sort_values("MAE").iloc[0]
    baseline_rows.append({"property": prop_name, "baseline": f"best_ML_model_({best_ml_row['model']})",
                           "MAE": best_ml_row["MAE"], "R2": best_ml_row["R2"], "n": int(best_ml_row["n"])})
    print(f"  {prop_name}: train-mean MAE={train_mean and np.mean(np.abs(y_ext-train_mean)):.4g}, "
          f"nearest-comp MAE={np.mean(np.abs(y_ext-nearest_comp_pred)):.4g}, "
          f"best ML MAE={best_ml_row['MAE']:.4g}")

pd.DataFrame(baseline_rows).to_csv(f"{DATA_DIR}/table_external_baselines.csv", index=False)
print("  No independently published baseline model exists in this paper's own bibliography for "
      "dielectric constant / refractive index / band gap zero-shot transfer specifically; "
      "the Khazana 2016 paper's own 11-polymer band-gap check is a validation set, not a predictive baseline model.")

# =====================================================================
# Task 7: uncertainty-quantification internal/external split
# =====================================================================
print("\n=== Task 7: uncertainty quantification internal vs external ===")
from sklearn.model_selection import GroupShuffleSplit

uq_pairs_rows = []
uq_spearman_ci_rows = []
uq_risk_coverage_rows = []
uq_abstention_rows = []
uq_conformal_rows = []

for prop_name, cfg in PROPERTIES.items():
    df, X, y, feat_cols = get_xy(prop_name)
    groups = df["formula_structural"]

    # ---- INTERNAL (held-out 20% Khazana split), same mechanism as existing uncertainty_quantification.csv ----
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
    tr_idx, te_idx = next(gss.split(X, y, groups))
    X_tr, X_te, y_tr, y_te = X.iloc[tr_idx], X.iloc[te_idx], y.iloc[tr_idx], y.iloc[te_idx]
    n_members = 30
    preds_int = np.zeros((n_members, len(te_idx)))
    for m in range(n_members):
        boot_idx = RNG.choice(len(X_tr), size=len(X_tr), replace=True)
        est = clone(build_model_zoo()["XGBoost"]).fit(X_tr.iloc[boot_idx], y_tr.iloc[boot_idx])
        preds_int[m] = est.predict(X_te)
    mean_int, std_int = preds_int.mean(axis=0), preds_int.std(axis=0)
    err_int = np.abs(y_te.to_numpy() - mean_int)
    for u, e in zip(std_int, err_int):
        uq_pairs_rows.append({"property": prop_name, "scope": "internal", "pred_uncertainty": u, "abs_error": e})
    rho_int, _ = spearmanr(std_int, err_int)

    boots = []
    rng_local = np.random.default_rng(3)
    n = len(std_int)
    for _ in range(1000):
        bi = rng_local.choice(n, size=n, replace=True)
        r, _ = spearmanr(std_int[bi], err_int[bi])
        boots.append(r)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    uq_spearman_ci_rows.append({"property": prop_name, "scope": "internal", "spearman_rho": rho_int,
                                 "ci_lo": lo, "ci_hi": hi, "n": n})

    order = np.argsort(std_int)
    err_sorted = err_int[order]
    for frac in np.arange(0.1, 1.01, 0.1):
        k = max(1, int(round(frac * n)))
        uq_risk_coverage_rows.append({"property": prop_name, "scope": "internal", "fraction_retained": round(frac, 2),
                                       "cumulative_MAE": err_sorted[:k].mean(), "n_retained": k})

    # ---- EXTERNAL (real test set), same bootstrap-ensemble mechanism, fit on FULL Khazana ----
    if cfg["external_path"] is None:
        print(f"  {prop_name}: no external target; internal-only UQ (matches existing Figure S4 panel reality)")
        continue
    ext_sub, _ = get_external(prop_name)
    ext_feat_cols = [c for c in feat_cols if c in ext_sub.columns]
    if set(ext_feat_cols) != set(feat_cols):
        continue
    X_ext = ext_sub[feat_cols]
    y_ext = ext_sub[cfg["external_col"]].to_numpy()

    preds_ext = np.zeros((n_members, len(y_ext)))
    for m in range(n_members):
        boot_idx = RNG.choice(len(X), size=len(X), replace=True)
        est = clone(build_model_zoo()["XGBoost"]).fit(X.iloc[boot_idx], y.iloc[boot_idx])
        preds_ext[m] = est.predict(X_ext)
    mean_ext, std_ext = preds_ext.mean(axis=0), preds_ext.std(axis=0)
    err_ext = np.abs(y_ext - mean_ext)
    for u, e in zip(std_ext, err_ext):
        uq_pairs_rows.append({"property": prop_name, "scope": "external", "pred_uncertainty": u, "abs_error": e})
    rho_ext, _ = spearmanr(std_ext, err_ext)

    n_ext = len(std_ext)
    boots = []
    for _ in range(1000):
        bi = rng_local.choice(n_ext, size=n_ext, replace=True)
        r, _ = spearmanr(std_ext[bi], err_ext[bi])
        boots.append(r)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    uq_spearman_ci_rows.append({"property": prop_name, "scope": "external", "spearman_rho": rho_ext,
                                 "ci_lo": lo, "ci_hi": hi, "n": n_ext})

    order_ext = np.argsort(std_ext)
    err_ext_sorted = err_ext[order_ext]
    full_mae_ext = err_ext.mean()
    for frac in np.arange(0.1, 1.01, 0.1):
        k = max(1, int(round(frac * n_ext)))
        uq_risk_coverage_rows.append({"property": prop_name, "scope": "external", "fraction_retained": round(frac, 2),
                                       "cumulative_MAE": err_ext_sorted[:k].mean(), "n_retained": k})

    for keep_frac in [0.5, 0.8]:
        k = max(1, int(round(keep_frac * n_ext)))
        kept_idx = order_ext[:k]
        mae_kept = err_ext[kept_idx].mean()
        y_true_kept, y_pred_kept = y_ext[kept_idx], mean_ext[kept_idx]
        r2_kept = full_metrics(y_true_kept, y_pred_kept)["R2"]
        r2_full = full_metrics(y_ext, mean_ext)["R2"]
        uq_abstention_rows.append({"property": prop_name, "keep_fraction": keep_frac,
                                    "MAE_all": full_mae_ext, "MAE_kept_most_confident": mae_kept,
                                    "R2_all": r2_full, "R2_kept_most_confident": r2_kept,
                                    "abstention_helps_MAE": mae_kept < full_mae_ext})

    if n_ext >= 40:
        rng_c = np.random.default_rng(11)
        perm = rng_c.permutation(n_ext)
        half = n_ext // 2
        calib_idx, test_idx = perm[:half], perm[half:]
        nonconf_calib = np.abs(y_ext[calib_idx] - mean_ext[calib_idx])
        q90 = np.quantile(nonconf_calib, 0.9)
        lo_pi = mean_ext[test_idx] - q90
        hi_pi = mean_ext[test_idx] + q90
        covered = (y_ext[test_idx] >= lo_pi) & (y_ext[test_idx] <= hi_pi)
        coverage = covered.mean()
        uq_conformal_rows.append({"property": prop_name, "n_calib": half, "n_test": n_ext - half,
                                   "nominal_coverage": 0.9, "empirical_coverage": coverage,
                                   "interval_halfwidth": q90})
    else:
        uq_conformal_rows.append({"property": prop_name, "n_calib": None, "n_test": n_ext,
                                   "nominal_coverage": 0.9, "empirical_coverage": None,
                                   "interval_halfwidth": None, "note": "external set too small (<40) to split meaningfully"})
    print(f"  {prop_name}: internal rho={rho_int:.2f} [{uq_spearman_ci_rows[-2]['ci_lo']:.2f},{uq_spearman_ci_rows[-2]['ci_hi']:.2f}], "
          f"external rho={rho_ext:.2f} [{lo:.2f},{hi:.2f}]")

pd.DataFrame(uq_pairs_rows).to_csv(f"{DATA_DIR}/uq_internal_external_pairs.csv", index=False)
pd.DataFrame(uq_spearman_ci_rows).to_csv(f"{DATA_DIR}/uq_spearman_bootstrap_ci.csv", index=False)
pd.DataFrame(uq_risk_coverage_rows).to_csv(f"{DATA_DIR}/uq_risk_coverage_curve.csv", index=False)
pd.DataFrame(uq_abstention_rows).to_csv(f"{DATA_DIR}/uq_abstention_test.csv", index=False)
pd.DataFrame(uq_conformal_rows).to_csv(f"{DATA_DIR}/uq_conformal_prediction.csv", index=False)

# =====================================================================
# Task 8: attribution-method agreement and stability
# =====================================================================
print("\n=== Task 8: attribution-method agreement/stability ===")
shap_arrays = joblib.load(f"{DATA_DIR}/shap_value_arrays.joblib")
feat_corr = joblib.load(f"{DATA_DIR}/feature_correlation_matrices.joblib")
sobol_df = pd.read_csv(f"{TABLES_DIR}/sobol_sensitivity.csv")

agreement_rows = []
cluster_rows = []
stability_rows = []

for prop_name in PROPERTIES:
    sv_dict = shap_arrays[prop_name]
    shap_vals = np.asarray(sv_dict["shap_values"])
    feat_cols_shap = sv_dict["feat_cols"]
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    shap_rank_series = pd.Series(mean_abs_shap, index=feat_cols_shap).sort_values(ascending=False)

    perm_path = f"{TABLES_DIR}/permutation_importance_{prop_name}.csv"
    try:
        perm_df = pd.read_csv(perm_path)
        perm_rank_series = perm_df.set_index(perm_df.columns[0]).iloc[:, 0].sort_values(ascending=False)
    except FileNotFoundError:
        df, X, y, feat_cols = get_xy(prop_name)
        m = clone(build_model_zoo()["XGBoost"]).fit(X, y)
        pi = permutation_importance(m, X, y, n_repeats=15, random_state=0, scoring="neg_mean_absolute_error")
        perm_rank_series = pd.Series(pi.importances_mean, index=feat_cols).sort_values(ascending=False)

    sobol_sub = sobol_df[sobol_df["property"] == prop_name].set_index("feature")["ST"].sort_values(ascending=False)

    common_feats = list(set(shap_rank_series.index) & set(perm_rank_series.index) & set(sobol_sub.index))
    methods = {"SHAP": shap_rank_series.reindex(common_feats),
               "Permutation": perm_rank_series.reindex(common_feats),
               "Sobol": sobol_sub.reindex(common_feats)}
    method_names = list(methods.keys())
    for i in range(len(method_names)):
        for j in range(i + 1, len(method_names)):
            a, b = methods[method_names[i]], methods[method_names[j]]
            rho, _ = spearmanr(a.rank(ascending=False), b.rank(ascending=False))
            top5_a, top5_b = set(a.nlargest(5).index), set(b.nlargest(5).index)
            top10_a, top10_b = set(a.nlargest(10).index), set(b.nlargest(10).index)
            agreement_rows.append({"property": prop_name, "method_a": method_names[i], "method_b": method_names[j],
                                    "spearman_rho_overlap_features": rho, "n_common_features": len(common_feats),
                                    "top5_overlap_count": len(top5_a & top5_b),
                                    "top10_overlap_count": len(top10_a & top10_b)})

    # fold stability using permutation importance on the real composition-grouped folds
    df, X, y, feat_cols = get_xy(prop_name)
    groups = df["formula_structural"]
    from sklearn.model_selection import GroupKFold
    gkf = GroupKFold(n_splits=5)
    fold_top5 = []
    for tr, te in gkf.split(X, y, groups):
        m = clone(build_model_zoo()["XGBoost"]).fit(X.iloc[tr], y.iloc[tr])
        pi = permutation_importance(m, X.iloc[te], y.iloc[te], n_repeats=10, random_state=0,
                                     scoring="neg_mean_absolute_error")
        top5 = set(pd.Series(pi.importances_mean, index=feat_cols).nlargest(5).index)
        fold_top5.append(top5)
    shared_all_folds = set.intersection(*fold_top5)
    union_folds = set.union(*fold_top5)
    stability_rows.append({"property": prop_name, "n_folds": 5,
                            "features_shared_across_all_folds": len(shared_all_folds),
                            "features_in_union_of_top5_across_folds": len(union_folds),
                            "shared_feature_names": ";".join(sorted(shared_all_folds))})

    corr_mat = feat_corr[prop_name]
    if not isinstance(corr_mat, pd.DataFrame):
        corr_mat = pd.DataFrame(corr_mat)
    cols = [c for c in corr_mat.columns if c in feat_cols]
    corr_mat = corr_mat.loc[cols, cols].fillna(0.0)
    dist = 1 - corr_mat.abs().to_numpy()
    np.fill_diagonal(dist, 0.0)
    dist = (dist + dist.T) / 2
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="average")
    cluster_ids = fcluster(Z, t=0.3, criterion="distance")
    imp_lookup = shap_rank_series.reindex(cols).fillna(0.0)
    for feat, cid, imp in zip(cols, cluster_ids, imp_lookup):
        cluster_rows.append({"property": prop_name, "feature": feat, "cluster_id": int(cid),
                              "feature_shap_importance": float(imp)})
    print(f"  {prop_name}: {len(set(cluster_ids))} feature clusters (0.3 corr-distance threshold), "
          f"{len(shared_all_folds)}/5-fold-stable top-5 features")

pd.DataFrame(agreement_rows).to_csv(f"{DATA_DIR}/table_attribution_method_agreement.csv", index=False)
pd.DataFrame(stability_rows).to_csv(f"{DATA_DIR}/table_attribution_fold_stability.csv", index=False)
cluster_df = pd.DataFrame(cluster_rows)
cluster_agg = cluster_df.groupby(["property", "cluster_id"])["feature_shap_importance"].agg(["sum", "max", "count"]).reset_index()
cluster_df.to_csv(f"{DATA_DIR}/table_feature_clusters_and_importance.csv", index=False)
cluster_agg.to_csv(f"{DATA_DIR}/table_feature_clusters_aggregated.csv", index=False)

print("\nAll 8 tasks complete.")
