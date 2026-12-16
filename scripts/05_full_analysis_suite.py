"""
Full diagnostic and robustness analysis suite, run after
04_train_benchmark.py. Covers sensitivity, ablation, attribution
(SHAP/LIME/permutation/PDP), uncertainty quantification,
representation/latent-space analysis, learning curves, robustness,
leakage/confounder checks, subgroup/slice analysis, failure-mode
inspection, bias-variance decomposition, hyperparameter sensitivity,
the Pareto cost/accuracy frontier, a committee ensemble blend, a
multi-task network ablation, a Williams/leverage applicability-domain
check, Cook's-distance influence cleaning, and three extra data-splitting
protocols.
"""
import os
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance, partial_dependence
from sklearn.manifold import TSNE
from sklearn.model_selection import GroupShuffleSplit, learning_curve
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_protocols import build_model_zoo, get_feature_columns, group_kfold_oof_predict
from metrics_full import full_metrics

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = f"{BASE_DIR}/data"
MODELS_DIR = f"{BASE_DIR}/models"
TABLES_DIR = f"{BASE_DIR}/tables"
os.makedirs(TABLES_DIR, exist_ok=True)

RNG = np.random.default_rng(42)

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
BEST_MODEL_NAME = "XGBoost"  # headline model for the heavier per-model analyses (SHAP/UQ/etc.); all 16 still get the core benchmark tables from script 04

all_results = {}


def get_xy(prop_name, feat_group="composition_only"):
    cfg = PROPERTIES[prop_name]
    y_col = cfg["khazana_col"]
    mask = khazana[y_col].notna()
    df = khazana.loc[mask].reset_index(drop=True)
    feat_cols = get_feature_columns(df, feat_group)
    return df, df[feat_cols], df[y_col], feat_cols


# =====================================================================
# 1. Sensitivity analysis: Sobol variance-based (SALib) + local-gradient proxy
# =====================================================================
print("=== 1. Sensitivity analysis (Sobol + local gradient) ===")
from SALib.sample import saltelli
from SALib.analyze import sobol

sobol_rows = []
for prop_name in PROPERTIES:
    df, X, y, feat_cols = get_xy(prop_name)
    model = clone(build_model_zoo()[BEST_MODEL_NAME])
    model.fit(X, y)

    # restrict Sobol to the top-12 features by simple RF importance (132-d Saltelli sampling is intractable)
    rf = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1).fit(X, y)
    top_idx = np.argsort(rf.feature_importances_)[::-1][:12]
    top_feats = [feat_cols[i] for i in top_idx]

    bounds = [[X[f].min(), X[f].max()] for f in top_feats]
    problem = {"num_vars": len(top_feats), "names": top_feats, "bounds": bounds}
    param_values = saltelli.sample(problem, 256, calc_second_order=False)

    X_base = pd.DataFrame(np.tile(X[top_feats].mean().values, (param_values.shape[0], 1)), columns=top_feats)
    X_base[top_feats] = param_values
    X_full_for_pred = pd.DataFrame(np.tile(X.mean().values, (param_values.shape[0], 1)), columns=feat_cols)
    X_full_for_pred[top_feats] = param_values
    Y_sobol = model.predict(X_full_for_pred)
    Si = sobol.analyze(problem, Y_sobol, calc_second_order=False)
    for i, f in enumerate(top_feats):
        sobol_rows.append({"property": prop_name, "feature": f, "S1": Si["S1"][i], "ST": Si["ST"][i]})
    print(f"  {prop_name}: top Sobol-ST feature = {top_feats[np.argmax(Si['ST'])]} (ST={max(Si['ST']):.3f})")

pd.DataFrame(sobol_rows).to_csv(f"{TABLES_DIR}/sobol_sensitivity.csv", index=False)

# =====================================================================
# 2. Feature-group ablation (composition-only vs +structural) -- read from script 04's output
# =====================================================================
print("\n=== 2. Feature-group ablation (from script 04 in-distribution results) ===")
id_metrics = pd.read_csv(f"{DATA_DIR}/results_in_distribution_metrics.csv")
ablation = id_metrics.pivot_table(index=["property", "model"], columns="feature_group", values="MAE").reset_index()
ablation["pct_change_MAE_adding_structural"] = (ablation["all"] - ablation["composition_only"]) / ablation["composition_only"] * 100
ablation.to_csv(f"{TABLES_DIR}/feature_group_ablation.csv", index=False)

# =====================================================================
# 3. Attribution: SHAP, permutation importance, PDP (LIME added below)
# =====================================================================
print("\n=== 3. Attribution (SHAP + permutation + PDP + LIME) ===")
import shap
from lime.lime_tabular import LimeTabularExplainer

attribution_summary = []
for prop_name in PROPERTIES:
    df, X, y, feat_cols = get_xy(prop_name)
    model = clone(build_model_zoo()[BEST_MODEL_NAME]).fit(X, y)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top5_shap = np.array(feat_cols)[np.argsort(mean_abs_shap)[::-1][:5]]

    pi = permutation_importance(model, X, y, n_repeats=15, random_state=0, n_jobs=-1)
    top5_perm = np.array(feat_cols)[np.argsort(pi.importances_mean)[::-1][:5]]

    lime_explainer = LimeTabularExplainer(X.values, feature_names=feat_cols, mode="regression", random_state=0)
    lime_top_feats_counter = {}
    sample_idx = RNG.choice(len(X), size=min(20, len(X)), replace=False)
    for i in sample_idx:
        exp = lime_explainer.explain_instance(X.values[i], model.predict, num_features=5)
        for feat_desc, weight in exp.as_list():
            for f in feat_cols:
                if f in feat_desc:
                    lime_top_feats_counter[f] = lime_top_feats_counter.get(f, 0) + abs(weight)
                    break
    lime_top5 = sorted(lime_top_feats_counter, key=lime_top_feats_counter.get, reverse=True)[:5]

    # PDP for the single top-SHAP feature
    top_feat = top5_shap[0]
    pdp = partial_dependence(model, X, [feat_cols.index(top_feat)], kind="average")

    attribution_summary.append({
        "property": prop_name, "top5_shap": list(top5_shap), "top5_permutation": list(top5_perm),
        "top5_lime": lime_top5, "pdp_feature": top_feat,
        "pdp_x_range": [float(pdp["grid_values"][0].min()), float(pdp["grid_values"][0].max())],
        "pdp_y_range": [float(pdp["average"][0].min()), float(pdp["average"][0].max())],
    })
    print(f"  {prop_name}: SHAP top1={top5_shap[0]}, perm top1={top5_perm[0]}, LIME top1={lime_top5[0] if lime_top5 else None}")

pd.DataFrame(attribution_summary).to_csv(f"{TABLES_DIR}/attribution_summary.csv", index=False)

# =====================================================================
# 4. Uncertainty quantification: bootstrap ensemble + calibration
# =====================================================================
print("\n=== 4. Uncertainty quantification (ensemble epistemic UQ + calibration) ===")
uq_rows = []
for prop_name in PROPERTIES:
    df, X, y, feat_cols = get_xy(prop_name)
    groups = df["formula_structural"]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
    tr_idx, te_idx = next(gss.split(X, y, groups))
    X_tr, X_te, y_tr, y_te = X.iloc[tr_idx], X.iloc[te_idx], y.iloc[tr_idx], y.iloc[te_idx]

    n_members = 30
    preds = np.zeros((n_members, len(te_idx)))
    for m in range(n_members):
        boot_idx = RNG.choice(len(X_tr), size=len(X_tr), replace=True)
        est = clone(build_model_zoo()[BEST_MODEL_NAME])
        est.fit(X_tr.iloc[boot_idx], y_tr.iloc[boot_idx])
        preds[m] = est.predict(X_te)
    pred_mean = preds.mean(axis=0)
    pred_std = preds.std(axis=0)
    err = np.abs(y_te.to_numpy() - pred_mean)
    z95 = 1.96
    coverage_95 = np.mean(err <= z95 * pred_std)
    rho, _ = spearmanr(pred_std, err)
    uq_rows.append({"property": prop_name, "n_test": len(te_idx), "nominal_95pct_coverage": coverage_95,
                     "spearman_uncertainty_vs_error": rho, "mean_pred_std": pred_std.mean()})
    print(f"  {prop_name}: 95% nominal coverage={coverage_95:.2f}, uncertainty-error rho={rho:.2f}")

pd.DataFrame(uq_rows).to_csv(f"{TABLES_DIR}/uncertainty_quantification.csv", index=False)

# =====================================================================
# 5. Representation / latent-space analysis: PCA, t-SNE, UMAP, linear probe
# =====================================================================
print("\n=== 5. Representation analysis (PCA, t-SNE, UMAP, linear probing) ===")
import umap

repr_rows = []
for prop_name in PROPERTIES:
    df, X, y, feat_cols = get_xy(prop_name)
    Xs = StandardScaler().fit_transform(X)

    pca = PCA(n_components=2, random_state=0).fit(Xs)
    pca_coords = pca.transform(Xs)
    tsne_coords = TSNE(n_components=2, random_state=0, perplexity=30, init="pca").fit_transform(Xs)
    umap_coords = umap.UMAP(n_components=2, random_state=0).fit_transform(Xs)

    # linear probe: how much of the target is linearly recoverable from the 2D embedding alone
    for name, coords in [("PCA", pca_coords), ("tSNE", tsne_coords), ("UMAP", umap_coords)]:
        probe = LinearRegression().fit(coords, y)
        r2_probe = probe.score(coords, y)
        repr_rows.append({"property": prop_name, "method": name, "linear_probe_R2_on_target": r2_probe})
    print(f"  {prop_name}: PCA explained_variance={pca.explained_variance_ratio_.sum():.2f}")

pd.DataFrame(repr_rows).to_csv(f"{TABLES_DIR}/representation_analysis.csv", index=False)

# =====================================================================
# 6. Learning curves
# =====================================================================
print("\n=== 6. Learning curves ===")
lc_rows = []
for prop_name in PROPERTIES:
    df, X, y, feat_cols = get_xy(prop_name)
    model = clone(build_model_zoo()[BEST_MODEL_NAME])
    train_sizes, train_scores, test_scores = learning_curve(
        model, X, y, cv=5, train_sizes=np.linspace(0.1, 1.0, 8), scoring="neg_mean_absolute_error", n_jobs=-1)
    for ts, tr, te in zip(train_sizes, train_scores.mean(axis=1), test_scores.mean(axis=1)):
        lc_rows.append({"property": prop_name, "train_size": int(ts), "train_MAE": -tr, "cv_MAE": -te})
pd.DataFrame(lc_rows).to_csv(f"{TABLES_DIR}/learning_curves.csv", index=False)
print("  done")

# =====================================================================
# 7. Robustness / stress testing: Gaussian noise injection on features
# =====================================================================
print("\n=== 7. Robustness (noise-injection stress test) ===")
robust_rows = []
for prop_name in PROPERTIES:
    df, X, y, feat_cols = get_xy(prop_name)
    groups = df["formula_structural"]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
    tr_idx, te_idx = next(gss.split(X, y, groups))
    model = clone(build_model_zoo()[BEST_MODEL_NAME]).fit(X.iloc[tr_idx], y.iloc[tr_idx])
    X_te, y_te = X.iloc[te_idx], y.iloc[te_idx]
    base_mae = full_metrics(y_te, model.predict(X_te))["MAE"]
    feat_std = X.std()
    for noise_level in [0.0, 0.05, 0.10, 0.20, 0.50]:
        X_noisy = X_te + RNG.normal(0, noise_level, X_te.shape) * feat_std.values
        mae = full_metrics(y_te, model.predict(X_noisy))["MAE"]
        robust_rows.append({"property": prop_name, "noise_level_frac_of_std": noise_level,
                             "MAE": mae, "MAE_degradation_pct": (mae - base_mae) / base_mae * 100})
pd.DataFrame(robust_rows).to_csv(f"{TABLES_DIR}/robustness_noise_injection.csv", index=False)
print("  done")

# =====================================================================
# 8. Data leakage / confounder check
# =====================================================================
print("\n=== 8. Data leakage / confounder check ===")
leak_rows = []
for prop_name in PROPERTIES:
    df, X, y, feat_cols = get_xy(prop_name)
    # (a) duplicate-formula leakage check: any formula_structural group spanning >1 "source"?
    dup_formula_multi_source = df.groupby("formula_structural")["source"].nunique()
    n_leaky_groups = (dup_formula_multi_source > 1).sum()
    # (b) class confounder check: does polymer 'class' alone predict the target as well as composition?
    class_dummies = pd.get_dummies(df["class"])
    class_model = LinearRegression().fit(class_dummies, y)
    class_r2 = class_model.score(class_dummies, y)
    leak_rows.append({"property": prop_name, "n_formula_groups_spanning_multiple_sources": int(n_leaky_groups),
                       "class_only_R2_confounder_check": class_r2})
pd.DataFrame(leak_rows).to_csv(f"{TABLES_DIR}/leakage_confounder_check.csv", index=False)
print("  done (see tables/leakage_confounder_check.csv)")

# =====================================================================
# 9. Subgroup / slice analysis (by polymer class) + 10. failure-mode (worst predictions)
# =====================================================================
print("\n=== 9/10. Subgroup analysis + failure-mode (worst predictions) ===")
subgroup_rows, worst_rows = [], []
for prop_name in PROPERTIES:
    df, X, y, feat_cols = get_xy(prop_name)
    groups = df["formula_structural"]
    oof, _ = group_kfold_oof_predict(lambda: clone(build_model_zoo()[BEST_MODEL_NAME]), X, y, groups, n_splits=5)
    resid = np.abs(y.to_numpy() - oof)
    for cls in df["class"].unique():
        m = df["class"] == cls
        if m.sum() < 5:
            continue
        subgroup_rows.append({"property": prop_name, "class": cls, "n": int(m.sum()), "MAE": resid[m.values].mean()})
    worst_idx = np.argsort(resid)[::-1][:10]
    for i in worst_idx:
        worst_rows.append({"property": prop_name, "cif_file": df.iloc[i]["cif_file"], "label": df.iloc[i]["label"],
                            "true": float(y.iloc[i]), "pred": float(oof[i]), "abs_error": float(resid[i])})
pd.DataFrame(subgroup_rows).to_csv(f"{TABLES_DIR}/subgroup_analysis_by_class.csv", index=False)
pd.DataFrame(worst_rows).to_csv(f"{TABLES_DIR}/worst_predictions.csv", index=False)
print("  done")

# =====================================================================
# 11. Bias-variance decomposition
# =====================================================================
print("\n=== 11. Bias-variance decomposition ===")
bv_rows = []
for prop_name in PROPERTIES:
    df, X, y, feat_cols = get_xy(prop_name)
    groups = df["formula_structural"]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0)
    tr_idx, te_idx = next(gss.split(X, y, groups))
    X_tr, X_te, y_tr, y_te = X.iloc[tr_idx], X.iloc[te_idx], y.iloc[tr_idx], y.iloc[te_idx]
    n_boot = 50
    preds = np.zeros((n_boot, len(te_idx)))
    for b in range(n_boot):
        bi = RNG.choice(len(X_tr), size=len(X_tr), replace=True)
        est = clone(build_model_zoo()[BEST_MODEL_NAME]).fit(X_tr.iloc[bi], y_tr.iloc[bi])
        preds[b] = est.predict(X_te)
    mean_pred = preds.mean(axis=0)
    bias_sq = np.mean((mean_pred - y_te.to_numpy()) ** 2)
    variance = np.mean(preds.var(axis=0))
    mse = np.mean((preds - y_te.to_numpy()) ** 2)
    bv_rows.append({"property": prop_name, "bias_sq": bias_sq, "variance": variance, "MSE": mse,
                     "bias_sq_frac_of_MSE": bias_sq / mse, "variance_frac_of_MSE": variance / mse})
pd.DataFrame(bv_rows).to_csv(f"{TABLES_DIR}/bias_variance_decomposition.csv", index=False)
print("  done")

# =====================================================================
# 12. Hyperparameter sensitivity sweep (best model family only)
# =====================================================================
print("\n=== 12. Hyperparameter sensitivity sweep (XGBoost) ===")
from xgboost import XGBRegressor
hp_rows = []
for prop_name in PROPERTIES:
    df, X, y, feat_cols = get_xy(prop_name)
    groups = df["formula_structural"]
    for max_depth in [2, 3, 4, 6, 8]:
        for n_estimators in [50, 150, 300, 600]:
            model = XGBRegressor(n_estimators=n_estimators, max_depth=max_depth, learning_rate=0.08,
                                  random_state=0, n_jobs=-1, verbosity=0)
            oof, _ = group_kfold_oof_predict(lambda m=model: clone(m), X, y, groups, n_splits=5)
            valid = ~np.isnan(oof)
            mae = full_metrics(y[valid], oof[valid])["MAE"]
            hp_rows.append({"property": prop_name, "max_depth": max_depth, "n_estimators": n_estimators, "MAE": mae})
pd.DataFrame(hp_rows).to_csv(f"{TABLES_DIR}/hyperparameter_sensitivity.csv", index=False)
print("  done")

# =====================================================================
# 13. Pareto frontier / computational complexity (reuse script 04's fit_times)
# =====================================================================
print("\n=== 13. Pareto frontier / computational complexity ===")
id_metrics_co = id_metrics[id_metrics["feature_group"] == "composition_only"]
pareto = id_metrics_co[["property", "model", "MAE", "fit_time_s"]].copy()
pareto.to_csv(f"{TABLES_DIR}/pareto_frontier_cost_accuracy.csv", index=False)
print("  done")

# =====================================================================
# 14. Committee / ensemble blend
# =====================================================================
print("\n=== 14. Committee ensemble blend ===")
committee_rows = []
for prop_name in PROPERTIES:
    df, X, y, feat_cols = get_xy(prop_name)
    groups = df["formula_structural"]
    zoo = build_model_zoo()
    member_names = ["RandomForest", "XGBoost", "LightGBM", "GradientBoosting", "KernelRidge_RBF"]
    oof_matrix = {}
    for name in member_names:
        oof, _ = group_kfold_oof_predict(lambda m=zoo[name]: clone(m), X, y, groups, n_splits=5)
        oof_matrix[name] = oof
    oof_df = pd.DataFrame(oof_matrix)
    valid = oof_df.notna().all(axis=1)
    committee_pred = oof_df[valid].mean(axis=1).to_numpy()
    committee_mae = full_metrics(y[valid].to_numpy(), committee_pred)["MAE"]
    member_maes = {name: full_metrics(y[valid].to_numpy(), oof_df.loc[valid, name].to_numpy())["MAE"] for name in member_names}
    best_member_mae = min(member_maes.values())
    committee_rows.append({"property": prop_name, "committee_MAE": committee_mae, "best_individual_member_MAE": best_member_mae,
                            "committee_beats_best_individual": committee_mae < best_member_mae, **{f"{k}_MAE": v for k, v in member_maes.items()}})
pd.DataFrame(committee_rows).to_csv(f"{TABLES_DIR}/committee_ensemble_blend.csv", index=False)
print("  done")

# =====================================================================
# 15. Multi-task network ablation (joint 3-property MLP vs single-task MLPs)
# =====================================================================
print("\n=== 15. Multi-task network ablation ===")
multitask_rows = []
joint_props = ["dielectric_total", "refractive_index", "bandgap_hse06"]
common_mask = khazana[[PROPERTIES[p]["khazana_col"] for p in joint_props]].notna().all(axis=1)
df_joint = khazana.loc[common_mask].reset_index(drop=True)
feat_cols = get_feature_columns(df_joint, "composition_only")
X_joint = df_joint[feat_cols]
Y_joint = df_joint[[PROPERTIES[p]["khazana_col"] for p in joint_props]]
groups_joint = df_joint["formula_structural"]
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
tr_idx, te_idx = next(gss.split(X_joint, Y_joint, groups_joint))
scaler = StandardScaler().fit(X_joint.iloc[tr_idx])
Xtr_s = scaler.transform(X_joint.iloc[tr_idx])
Xte_s = scaler.transform(X_joint.iloc[te_idx])

multitask_model = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=3000, random_state=0, early_stopping=True)
multitask_model.fit(Xtr_s, Y_joint.iloc[tr_idx])
multi_pred = multitask_model.predict(Xte_s)

for i, prop_name in enumerate(joint_props):
    single_model = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=3000, random_state=0, early_stopping=True)
    single_model.fit(Xtr_s, Y_joint.iloc[tr_idx, i])
    single_pred = single_model.predict(Xte_s)
    multi_mae = full_metrics(Y_joint.iloc[te_idx, i].to_numpy(), multi_pred[:, i])["MAE"]
    single_mae = full_metrics(Y_joint.iloc[te_idx, i].to_numpy(), single_pred)["MAE"]
    multitask_rows.append({"property": prop_name, "multitask_MLP_MAE": multi_mae, "singletask_MLP_MAE": single_mae,
                            "multitask_helps": multi_mae < single_mae, "n_shared_rows": int(common_mask.sum())})
pd.DataFrame(multitask_rows).to_csv(f"{TABLES_DIR}/multitask_dnn_ablation.csv", index=False)
print("  done")

# =====================================================================
# 16. Williams / leverage applicability-domain check (external sets vs Khazana training domain)
# =====================================================================
print("\n=== 16. Williams/leverage applicability-domain check ===")
williams_rows = []
for prop_name, cfg in PROPERTIES.items():
    if cfg["external_path"] is None:
        continue
    df, X, y, feat_cols = get_xy(prop_name)
    ext = pd.read_csv(cfg["external_path"])
    ext_valid = ext[cfg["external_col"]].notna() & ext.get("khazana_element_set_match", pd.Series([True]*len(ext))).fillna(False)
    ext_sub = ext.loc[ext_valid]
    missing = set(feat_cols) - set(ext_sub.columns)
    if missing:
        continue
    X_ext = ext_sub[feat_cols]

    Xs = StandardScaler().fit(X)
    Xtr_std = Xs.transform(X)
    Xte_std = Xs.transform(X_ext)
    XtX_inv = np.linalg.pinv(Xtr_std.T @ Xtr_std)
    h_train = np.einsum("ij,jk,ik->i", Xtr_std, XtX_inv, Xtr_std)
    h_test = np.einsum("ij,jk,ik->i", Xte_std, XtX_inv, Xte_std)
    h_star = 3 * (len(feat_cols) + 1) / len(X)  # standard Williams-plot warning leverage
    frac_outside_domain = (h_test > h_star).mean()
    williams_rows.append({"property": prop_name, "external_source": cfg["external_name"],
                           "leverage_warning_threshold_hstar": h_star,
                           "frac_external_points_outside_applicability_domain": frac_outside_domain,
                           "mean_leverage_train": h_train.mean(), "mean_leverage_external": h_test.mean()})
pd.DataFrame(williams_rows).to_csv(f"{TABLES_DIR}/williams_leverage_applicability_domain.csv", index=False)
print("  done")

# =====================================================================
# 17. Training-data influence / leverage cleaning (Cook's distance, on a linear-probe surrogate)
# =====================================================================
print("\n=== 17. Training-data influence cleaning (Cook's distance) ===")
cooks_rows = []
for prop_name in PROPERTIES:
    df, X, y, feat_cols = get_xy(prop_name)
    Xs = StandardScaler().fit_transform(X)
    lr = LinearRegression().fit(Xs, y)
    resid = y.to_numpy() - lr.predict(Xs)
    XtX_inv = np.linalg.pinv(Xs.T @ Xs)
    h = np.einsum("ij,jk,ik->i", Xs, XtX_inv, Xs)
    p = Xs.shape[1]
    mse = np.mean(resid ** 2)
    cooks_d = (resid ** 2 / (p * mse)) * (h / (1 - h) ** 2)
    n_influential = (cooks_d > 4 / len(X)).sum()
    top_influential_idx = np.argsort(cooks_d)[::-1][:10]
    for i in top_influential_idx:
        cooks_rows.append({"property": prop_name, "cif_file": df.iloc[i]["cif_file"], "label": df.iloc[i]["label"],
                            "cooks_distance": float(cooks_d[i]), "leverage_h": float(h[i])})
    print(f"  {prop_name}: {n_influential} points above the standard 4/n Cook's-distance threshold")
pd.DataFrame(cooks_rows).to_csv(f"{TABLES_DIR}/cooks_distance_influential_points.csv", index=False)

# =====================================================================
# 18. Three additional within-Khazana splitting protocols
# =====================================================================
print("\n=== 18. Additional splitting protocols (source-holdout, class-holdout, property-extrapolation) ===")
extra_split_rows = []
for prop_name in PROPERTIES:
    df, X, y, feat_cols = get_xy(prop_name)

    # (a) literature-source holdout: hold out the 20% rarest sources as test
    src_counts = df["source"].value_counts().sort_values(ascending=True)
    rare_sources = src_counts[src_counts.cumsum() <= 0.2 * len(df)].index
    test_mask_src = df["source"].isin(rare_sources)
    if test_mask_src.sum() >= 10 and (~test_mask_src).sum() >= 10:
        model = clone(build_model_zoo()[BEST_MODEL_NAME]).fit(X[~test_mask_src], y[~test_mask_src])
        mae = full_metrics(y[test_mask_src].to_numpy(), model.predict(X[test_mask_src]))["MAE"]
        extra_split_rows.append({"property": prop_name, "protocol": "literature_source_holdout", "MAE": mae, "n_test": int(test_mask_src.sum())})

    # (b) structural-class holdout: train on 4 of 5 classes, test on the smallest held-out class
    smallest_class = df["class"].value_counts().idxmin()
    test_mask_cls = df["class"] == smallest_class
    if test_mask_cls.sum() >= 10:
        model = clone(build_model_zoo()[BEST_MODEL_NAME]).fit(X[~test_mask_cls], y[~test_mask_cls])
        mae = full_metrics(y[test_mask_cls].to_numpy(), model.predict(X[test_mask_cls]))["MAE"]
        extra_split_rows.append({"property": prop_name, "protocol": f"class_holdout_{smallest_class}", "MAE": mae, "n_test": int(test_mask_cls.sum())})

    # (c) property-value extrapolation: train on bottom 80% of target values, test on top 20%
    thresh = y.quantile(0.8)
    test_mask_extrap = y >= thresh
    model = clone(build_model_zoo()[BEST_MODEL_NAME]).fit(X[~test_mask_extrap], y[~test_mask_extrap])
    mae = full_metrics(y[test_mask_extrap].to_numpy(), model.predict(X[test_mask_extrap]))["MAE"]
    extra_split_rows.append({"property": prop_name, "protocol": "property_value_extrapolation_top20pct", "MAE": mae, "n_test": int(test_mask_extrap.sum())})

pd.DataFrame(extra_split_rows).to_csv(f"{TABLES_DIR}/additional_splitting_protocols.csv", index=False)
print("  done")

print("\nAll analysis-suite tables saved to tables/.")
