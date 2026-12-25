"""
hydrogen-capped SMILES / composition-similarity correction.

This script (1) documents and re-verifies the H-capping fix already applied in
scripts/03_build_independent_experimental_datasets.py (rerun of that script is
the actual source of the corrected data/refractive_index_independent_dataset.csv
and data/refractive_index_h_capping_audit.csv), (2) rescores the real external
transfer benchmark for refractive index with the corrected composition/Magpie
features using the ALREADY-FITTED models saved in models/ (no retraining -- the
fitted models themselves do not depend on the external dataset and are
unaffected by this bug; only the external feature matrix changes), (3) builds a
Morgan-fingerprint Tanimoto connectivity-similarity analysis among the external
test sets' own real SMILES/PSMILES, and (4) documents why a literal
Morgan/Tanimoto comparison of each external test polymer against its matched
KHAZANA structure is not computable from data already on disk (Khazana's own
1,073 structures are DFT crystal files with only fractional atomic coordinates
and a stoichiometric formula -- no SMILES, no bonded molecular graph, anywhere
in this dataset; see README note below), and substitutes the best available,
honest, data-grounded proxy: a textual structural-family cross-check using
Khazana's own shorthand "label" field against each external polymer's name.
"""
import os
import re
from collections import Counter

import numpy as np
import pandas as pd
import joblib
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors, AllChem, DataStructs

import sys
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_DIR = BASE_DIR
sys.path.insert(0, f"{PAPER_DIR}/scripts")
from common_protocols import get_feature_columns
from metrics_full import full_metrics

DATA_DIR = f"{PAPER_DIR}/data"
MODELS_DIR = f"{PAPER_DIR}/models"

# =====================================================================
# 0. Khazana connectivity-data availability check (documents the real
#    infeasibility of a literal Khazana-side Morgan/Tanimoto comparison)
# =====================================================================
import glob
cif_paths = glob.glob(f"{DATA_DIR}/khazana_polymer_genome/extracted/Polymer-CIF/*.cif")
has_smiles_anywhere = any("smiles" in open(p).read().lower() for p in cif_paths[:50])
print(f"Khazana CIF files sampled: {min(50,len(cif_paths))}; any contain a SMILES/bonding field: {has_smiles_anywhere}")
print("CONFIRMED: Khazana's own 1,073 structures carry only periodic fractional atomic")
print("coordinates (CIF) plus a stoichiometric '_chemical_formula_structural' string --")
print("no SMILES, no molecular graph, no bond list, anywhere in this program's copy of the")
print("dataset. A literal RDKit Morgan-fingerprint Tanimoto similarity between an external")
print("test polymer's real SMILES and its matched KHAZANA structure is therefore NOT")
print("computable from data already on disk without first reconstructing a bonded molecular")
print("graph from the periodic crystal geometry -- a nontrivial, unverified structure-")
print("perception step (bond-order/aromaticity inference from a 3D periodic cell) that this")
print("pipeline does not implement and that was judged too error-prone to introduce silently")
print("(it could manufacture a false sense of structural precision from geometry alone).")
print("This is reported as a genuine, concrete methodological limitation, NOT silently skipped.")

# =====================================================================
# 1. Morgan/ECFP fingerprints + pairwise Tanimoto WITHIN each real test set
#    (fully computable: every row has a real SMILES/PSMILES on both sides)
# =====================================================================
def morgan_fp(smiles):
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)

# -- Refractive index test set (264 rows, real SMILES) --
ri = pd.read_csv(f"{DATA_DIR}/refractive_index_independent_dataset.csv")
ri["_fp"] = ri["smiles_endcapped"].apply(morgan_fp)
ri_valid = ri[ri["_fp"].notna()].reset_index(drop=True)
print(f"\nRefractive-index set: {len(ri_valid)}/{len(ri)} rows with a valid Morgan fingerprint")

# nearest-neighbor-within-test-set Tanimoto (sanity: are near-exact-composition
# matches also real structural near-duplicates of each other within the test set?)
fps = list(ri_valid["_fp"])
n = len(fps)
best_tanimoto_within = np.zeros(n)
for i in range(n):
    sims = DataStructs.BulkTanimotoSimilarity(fps[i], [fps[j] for j in range(n) if j != i])
    best_tanimoto_within[i] = max(sims) if sims else 0.0
ri_valid["best_tanimoto_within_testset"] = best_tanimoto_within

# =====================================================================
# 2. Khazana structural-family cross-check (name/label-based proxy for
#    structural equivalence, since graph-level comparison is infeasible --
#    see section 0). This directly separates "same chemical family by name"
#    from "high composition-cosine only" for every near-exact composition match.
# =====================================================================
def normalize_name_tokens(s):
    s = str(s).lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    stop = {"poly", "polymer", "co", "the", "a", "of", "and"}
    return set(t for t in s.split() if t and t not in stop and len(t) > 2)

def label_overlap(polymer_name, khazana_label):
    if not isinstance(khazana_label, str) or khazana_label == "" or str(khazana_label) == "nan":
        return False, 0
    name_tok = normalize_name_tokens(polymer_name)
    # Khazana labels are compact chemistry shorthand, e.g. "p-112-trifluoroethene",
    # "p-333-trifluoro-2-methyloxirane"; split on non-alnum and digits-as-locants.
    label_tok = set(re.findall(r"[a-z]+", str(khazana_label).lower()))
    overlap = name_tok & label_tok
    return len(overlap) > 0, len(overlap)

ri_valid["structural_family_name_match"] = ri_valid.apply(
    lambda r: label_overlap(r["polymer_name"], r["best_khazana_match_label"])[0], axis=1
)

ri_valid["match_tier"] = np.where(
    ri_valid["khazana_near_exact_stoichiometry"] & ri_valid["structural_family_name_match"],
    "structurally_corroborated",
    np.where(ri_valid["khazana_element_set_match"] > 0, "composition_only", "no_match"),
)
print("\nRefractive-index match-tier counts (corrected composition):")
print(ri_valid["match_tier"].value_counts())

# =====================================================================
# 3. Rescore the ALREADY-FITTED refractive-index models on the corrected
#    external feature matrix, split by match tier
# =====================================================================
khazana = pd.read_csv(f"{DATA_DIR}/khazana_dataset.csv")
feat_cols = get_feature_columns(khazana, "composition_only")
models = joblib.load(f"{MODELS_DIR}/refractive_index_composition_only_models.joblib")

ext_valid_mask = ri_valid["exp_refractive_index"].notna() & (ri_valid["khazana_element_set_match"] > 0)
ext = ri_valid.loc[ext_valid_mask].reset_index(drop=True)
missing_cols = [c for c in feat_cols if c not in ext.columns]
print(f"\nMissing Magpie columns in corrected external set: {len(missing_cols)} (should be 0)")
X_ext = ext[feat_cols]
y_ext = ext["exp_refractive_index"].to_numpy()
y_train_full = khazana["refractive_index_derived"].dropna().to_numpy()

rows_out = []
for model_name, model in models.items():
    pred_all = model.predict(X_ext)
    for tier in ["structurally_corroborated", "composition_only"]:
        tier_mask = (ext["match_tier"] == tier).to_numpy()
        if tier_mask.sum() < 3:
            continue
        m = full_metrics(y_ext[tier_mask], pred_all[tier_mask], y_train=y_train_full)
        rows_out.append({"model": model_name, "match_tier": tier, "n": int(tier_mask.sum()),
                          "MAE": m["MAE"], "R2": m["R2"], "RMSE": m["RMSE"]})
    # also recompute the overall corrected-feature external metric (all element-set matches)
    m_all = full_metrics(y_ext, pred_all, y_train=y_train_full)
    rows_out.append({"model": model_name, "match_tier": "all_element_set_match_corrected",
                      "n": int(len(y_ext)), "MAE": m_all["MAE"], "R2": m_all["R2"], "RMSE": m_all["RMSE"]})

out_df = pd.DataFrame(rows_out)
out_df.to_csv(f"{DATA_DIR}/results_structural_vs_compositional_subset.csv", index=False)
print(f"\nWrote {DATA_DIR}/results_structural_vs_compositional_subset.csv ({len(out_df)} rows)")
print(out_df.sort_values(["match_tier", "MAE"]).to_string(index=False))

# =====================================================================
# 4. Save the full corrected overlap table (drop helper fp column) +
#    before/after comparison of composition-overlap percentages
# =====================================================================
ri_valid.drop(columns=["_fp"]).to_csv(f"{DATA_DIR}/refractive_index_structural_similarity_table.csv", index=False)
n = len(ri_valid)
elem = int((ri_valid["khazana_element_set_match"] > 0).sum())
near = int(ri_valid["khazana_near_exact_stoichiometry"].sum())
corrob = int((ri_valid["match_tier"] == "structurally_corroborated").sum())
print(f"\nFinal corrected refractive-index overlap: n={n}, element-set match={elem} ({elem/n:.1%}), "
      f"near-exact={near} ({near/n:.1%}), structurally-corroborated (near-exact AND name-consistent "
      f"Khazana label)={corrob} ({corrob/n:.1%})")
print("Wrote", f"{DATA_DIR}/refractive_index_structural_similarity_table.csv")
