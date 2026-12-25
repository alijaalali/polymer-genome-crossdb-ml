"""
Core 16-model benchmark: in-distribution (Khazana, composition-
grouped 5-fold CV) and out-of-distribution zero-shot transfer to three
independent real-measured datasets (dielectric constant, refractive index,
band gap), plus the composition-vs-structural feature-group ablation on the
in-distribution protocol. Intended for batch execution given its runtime.
"""
import os
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

warnings.filterwarnings("ignore")

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_protocols import build_model_zoo, get_feature_columns, group_kfold_oof_predict, cluster_bootstrap_indices
from metrics_full import full_metrics

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_DIR = BASE_DIR
DATA_DIR = f"{PAPER_DIR}/data"
MODELS_DIR = f"{PAPER_DIR}/models"
N_BOOT = 2000
RNG = np.random.default_rng(0)

# (khazana_target_col, external_df_path_or_None, external_target_col, external_name)
PROPERTIES = {
    "dielectric_total": {
        "khazana_col": "dielectric_total",
        "external_path": f"{DATA_DIR}/dielectric_independent_dataset.csv",
        "external_col": "exp_dielectric_constant",
        "external_name": "ACS_Mater_Au_2024",
    },
    "refractive_index": {
        "khazana_col": "refractive_index_derived",
        "external_path": f"{DATA_DIR}/refractive_index_independent_dataset.csv",
        "external_col": "exp_refractive_index",
        "external_name": "Molecules_2020",
    },
    "bandgap_hse06": {
        "khazana_col": "bandgap_hse06_eV",
        "external_path": f"{DATA_DIR}/openpoly_dataset.csv",
        "external_col": "bandgap_eV",
        "external_name": "OpenPoly",
    },
    "atomization_energy": {
        "khazana_col": "atomization_energy_eV_per_atom",
        "external_path": None,
        "external_col": None,
        "external_name": None,
    },
}

khazana = pd.read_csv(f"{DATA_DIR}/khazana_dataset.csv")
khazana_groups = khazana["formula_structural"]
khazana_sources = khazana["source"]

all_id_metrics = []      # in-distribution OOF metrics, per (property, feature_group, model)
all_ood_metrics = []     # OOD zero-shot metrics, per (property, model, overlap_tier)
all_id_bootstrap = []    # bootstrap CI rows
all_ood_bootstrap = []
fit_times = []           # for Pareto/computational-complexity analysis later

t_start = time.time()

for prop_name, cfg in PROPERTIES.items():
    print(f"\n{'='*70}\nPROPERTY: {prop_name}\n{'='*70}")
    y_col = cfg["khazana_col"]
    mask = khazana[y_col].notna()
    X_all_feats = khazana.loc[mask].reset_index(drop=True)
    y = X_all_feats[y_col]
    groups = X_all_feats["formula_structural"]
    sources = X_all_feats["source"]
    print(f"Khazana usable rows: {len(X_all_feats)}")

    for feat_group in ["composition_only", "all"]:
        feat_cols = get_feature_columns(X_all_feats, feat_group)
        X = X_all_feats[feat_cols]
        zoo = build_model_zoo()
        for model_name, model in zoo.items():
            t0 = time.time()
            oof, fold_id = group_kfold_oof_predict(lambda m=model: clone(m), X, y, groups, n_splits=5)
            dt = time.time() - t0
            valid = ~np.isnan(oof)
            m = full_metrics(y[valid], oof[valid], y_train=y[valid], n_features=len(feat_cols))
            m.update({"property": prop_name, "feature_group": feat_group, "model": model_name,
                      "protocol": "in_distribution_groupkfold", "fit_time_s": dt})
            all_id_metrics.append(m)

            if feat_group == "composition_only":
                fit_times.append({"property": prop_name, "model": model_name, "fit_time_s": dt, "n_train": valid.sum()})

                # source-level cluster bootstrap on the OOF residuals
                y_valid = y[valid].to_numpy()
                oof_valid = oof[valid]
                src_valid = sources[valid].to_numpy()
                boot_rows = []
                for idxs in cluster_bootstrap_indices(src_valid, N_BOOT, RNG):
                    bm = full_metrics(y_valid[idxs], oof_valid[idxs], y_train=y_valid[idxs])
                    boot_rows.append(bm)
                boot_df = pd.DataFrame(boot_rows)
                ci = {"property": prop_name, "model": model_name, "protocol": "in_distribution_groupkfold"}
                for metric in ["MAE", "RMSE", "R2", "MAPE"]:
                    ci[f"{metric}_boot_mean"] = boot_df[metric].mean()
                    ci[f"{metric}_boot_lo"] = boot_df[metric].quantile(0.025)
                    ci[f"{metric}_boot_hi"] = boot_df[metric].quantile(0.975)
                all_id_bootstrap.append(ci)

            print(f"  [{feat_group:17s}] {model_name:20s} MAE={m['MAE']:.4g} R2={m['R2']:.3f} ({dt:.2f}s)")

    # ---- OOD zero-shot (composition-only features; external sets have no structural descriptors) ----
    if cfg["external_path"] is None:
        continue
    ext = pd.read_csv(cfg["external_path"])
    ext_y_col = cfg["external_col"]
    ext_valid = ext[ext_y_col].notna() & ext.get("khazana_element_set_match", pd.Series([True]*len(ext))).fillna(False)
    ext_sub = ext.loc[ext_valid].reset_index(drop=True)
    print(f"External ({cfg['external_name']}) usable OOD rows: {len(ext_sub)}")

    feat_cols = get_feature_columns(X_all_feats, "composition_only")
    X_train_full = X_all_feats[feat_cols]
    y_train_full = y
    ext_feat_cols = [c for c in feat_cols if c in ext_sub.columns]
    missing = set(feat_cols) - set(ext_feat_cols)
    if missing:
        print(f"  WARNING: external set missing {len(missing)} magpie cols, skipping OOD for this property")
        continue
    X_ext = ext_sub[feat_cols]
    y_ext = ext_sub[ext_y_col]
    near_exact_mask = ext_sub["khazana_near_exact_stoichiometry"].fillna(False).to_numpy()

    zoo = build_model_zoo()
    models_fitted = {}
    for model_name, model in zoo.items():
        m_fit = clone(model)
        t0 = time.time()
        m_fit.fit(X_train_full, y_train_full)
        dt_fit = time.time() - t0
        pred = m_fit.predict(X_ext)
        models_fitted[model_name] = m_fit

        for tier_name, tier_mask in [("all_element_set_match", np.ones(len(y_ext), dtype=bool)),
                                       ("near_exact_stoichiometry", near_exact_mask)]:
            if tier_mask.sum() < 3:
                continue
            yt, pt = y_ext.to_numpy()[tier_mask], pred[tier_mask]
            mm = full_metrics(yt, pt, y_train=y_train_full.to_numpy())
            mm.update({"property": prop_name, "model": model_name, "protocol": "OOD_zero_shot",
                       "external_source": cfg["external_name"], "overlap_tier": tier_name,
                       "n": int(tier_mask.sum()), "fit_time_s": dt_fit})
            all_ood_metrics.append(mm)

            # Row-level bootstrap for the external sets: each of the three real test sets is itself
            # drawn from a single literature source/pipeline (confirmed against their own SI tables),
            # so there is no deeper cluster/source variable available for these external rows and
            # row-level resampling is the correct, honestly-documented choice here -- this differs
            # from Khazana's own source-level cluster bootstrap above, which IS appropriate for
            # Khazana because it spans 35 distinct literature sources with real source clustering.
            boot_rows = []
            rng_local = np.random.default_rng(1)
            n_tier = tier_mask.sum()
            for _ in range(N_BOOT):
                idxs = rng_local.choice(n_tier, size=n_tier, replace=True)
                boot_rows.append(full_metrics(yt[idxs], pt[idxs], y_train=y_train_full.to_numpy()))
            boot_df = pd.DataFrame(boot_rows)
            ci = {"property": prop_name, "model": model_name, "overlap_tier": tier_name,
                  "external_source": cfg["external_name"]}
            for metric in ["MAE", "RMSE", "R2", "MAPE"]:
                ci[f"{metric}_boot_mean"] = boot_df[metric].mean()
                ci[f"{metric}_boot_lo"] = boot_df[metric].quantile(0.025)
                ci[f"{metric}_boot_hi"] = boot_df[metric].quantile(0.975)
            all_ood_bootstrap.append(ci)

        print(f"  OOD [{model_name:20s}] all-tier MAE={mm['MAE'] if tier_mask.sum()>=3 else float('nan'):.4g}")

    joblib.dump(models_fitted, f"{MODELS_DIR}/{prop_name}_composition_only_models.joblib")

# ---- Save all results ----
pd.DataFrame(all_id_metrics).to_csv(f"{DATA_DIR}/results_in_distribution_metrics.csv", index=False)
pd.DataFrame(all_ood_metrics).to_csv(f"{DATA_DIR}/results_ood_zeroshot_metrics.csv", index=False)
pd.DataFrame(all_id_bootstrap).to_csv(f"{DATA_DIR}/results_in_distribution_bootstrap.csv", index=False)
pd.DataFrame(all_ood_bootstrap).to_csv(f"{DATA_DIR}/results_ood_bootstrap.csv", index=False)
pd.DataFrame(fit_times).to_csv(f"{DATA_DIR}/results_fit_times.csv", index=False)

print(f"\nTotal wall time: {time.time()-t_start:.1f}s")
print("Done. Saved result CSVs to data/ and fitted models to models/.")
