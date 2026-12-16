"""
Shared model zoo, feature-group definitions, and splitting/bootstrap
helpers for the 16-model benchmark and the analysis suite.
"""
import numpy as np
from sklearn.ensemble import (
    RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR
from sklearn.linear_model import Ridge, Lasso, ElasticNet, BayesianRidge
from sklearn.neural_network import MLPRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

RANDOM_STATE = 0


def _scaled(estimator):
    return Pipeline([("scaler", StandardScaler()), ("model", estimator)])


def build_model_zoo():
    """Returns an ordered dict of 16 model-family name -> fresh unfit estimator."""
    gp_kernel = ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=1.0)
    return {
        "RandomForest": RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
        "HistGradientBoosting": HistGradientBoostingRegressor(random_state=RANDOM_STATE),
        "XGBoost": XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.08,
                                 random_state=RANDOM_STATE, n_jobs=-1, verbosity=0),
        "LightGBM": LGBMRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1, verbosity=-1),
        "KNN": _scaled(KNeighborsRegressor(n_neighbors=5)),
        "KernelRidge_RBF": _scaled(KernelRidge(kernel="rbf", alpha=1.0, gamma=0.01)),
        "SVR_RBF": _scaled(SVR(kernel="rbf", C=10.0, epsilon=0.05)),
        "SVR_Linear": _scaled(SVR(kernel="linear", C=1.0, epsilon=0.05)),
        "Ridge": _scaled(Ridge(alpha=1.0, random_state=RANDOM_STATE)),
        "Lasso": _scaled(Lasso(alpha=0.005, random_state=RANDOM_STATE, max_iter=20000)),
        "ElasticNet": _scaled(ElasticNet(alpha=0.005, l1_ratio=0.5, random_state=RANDOM_STATE, max_iter=20000)),
        "BayesianRidge": _scaled(BayesianRidge()),
        "MLP": _scaled(MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=3000,
                                     random_state=RANDOM_STATE, early_stopping=True)),
        "GaussianProcess": _scaled(GaussianProcessRegressor(kernel=gp_kernel, random_state=RANDOM_STATE,
                                                              normalize_y=True, n_restarts_optimizer=1)),
    }


MODEL_NAMES = list(build_model_zoo().keys())
assert len(MODEL_NAMES) == 16, f"expected 16 model families, got {len(MODEL_NAMES)}"

# --- Feature group definitions (for ablation) ---
MAGPIE_PREFIX = "magpie_"
STRUCTURAL_COLS = ["cell_volume_per_atom", "n_atom_types"]


def get_feature_columns(df, group="all"):
    magpie_cols = [c for c in df.columns if c.startswith(MAGPIE_PREFIX)]
    if group == "composition_only":
        return magpie_cols
    if group == "structural_only":
        return [c for c in STRUCTURAL_COLS if c in df.columns]
    return magpie_cols + [c for c in STRUCTURAL_COLS if c in df.columns]


def group_kfold_oof_predict(model_builder, X, y, groups, n_splits=5):
    """Leak-free (grouped) out-of-fold predictions. model_builder() returns a fresh estimator."""
    gkf = GroupKFold(n_splits=n_splits)
    oof = np.full(len(y), np.nan)
    fold_id = np.full(len(y), -1)
    for i, (tr, te) in enumerate(gkf.split(X, y, groups)):
        m = model_builder()
        m.fit(X.iloc[tr], y.iloc[tr])
        oof[te] = m.predict(X.iloc[te])
        fold_id[te] = i
    return oof, fold_id


def cluster_bootstrap_indices(cluster_ids, n_boot, rng):
    """Resample whole clusters (e.g. source papers) with replacement; return row-index arrays."""
    unique_clusters = np.unique(cluster_ids)
    cluster_to_rows = {c: np.where(cluster_ids == c)[0] for c in unique_clusters}
    for _ in range(n_boot):
        chosen = rng.choice(unique_clusters, size=len(unique_clusters), replace=True)
        rows = np.concatenate([cluster_to_rows[c] for c in chosen])
        yield rows
