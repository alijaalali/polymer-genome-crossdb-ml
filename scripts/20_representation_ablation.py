"""
Representation ablation: composition-only versus structural descriptors.

Scope note (real data-availability limitation, confirmed before writing this
script): Khazana's own 1,073 training structures carry no usable SMILES or
molecular bond graph anywhere on disk (only periodic fractional coordinates
and a stoichiometric formula string in each CIF). A Khazana-trained,
externally-scored zero-shot representation ablation is therefore not
possible with real data. This script instead runs a same-dataset,
grouped cross-validation ablation on each external test set's own real
measured property (refractive index; OpenPoly band gap), comparing
composition-only Magpie descriptors against three structural
representations built from the same real repeat-unit SMILES already on
disk. Dielectric constant has no SMILES in this pipeline at all and is
out of scope here.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from sklearn.base import clone

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_DIR = BASE_DIR
DATA_DIR = f"{PAPER_DIR}/data"

sys.path.insert(0, f"{PAPER_DIR}/scripts")
from common_protocols import build_model_zoo, group_kfold_oof_predict
from metrics_full import full_metrics

MODEL_SUBSET = ["RandomForest", "KernelRidge_RBF", "Ridge"]
MORGAN_RADIUS = 2
MORGAN_BITS = 2048

FUNCTIONAL_GROUP_SMARTS = {
    "n_carbonyl": "[CX3]=[OX1]",
    "n_cf_bond": "[#6][F]",
    "n_aromatic_ring": "a1aaaaa1",
    "n_hydroxyl": "[OX2H]",
    "n_secondary_amine": "[NX3;H1;!$(NC=O)]",
    "n_si_o": "[Si][O]",
}
FG_PATTERNS = {k: Chem.MolFromSmarts(v) for k, v in FUNCTIONAL_GROUP_SMARTS.items()}


def parse_mol(smiles):
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    return mol


def morgan_bits(mol):
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, MORGAN_RADIUS, nBits=MORGAN_BITS)
    return np.array(fp, dtype=np.float32)


def rdkit_2d(mol):
    vals = {}
    for name, fn in Descriptors.CalcMolDescriptors(mol).items() if hasattr(Descriptors, "CalcMolDescriptors") else []:
        vals[name] = fn
    if not vals:
        vals = {name: fn(mol) for name, fn in Descriptors._descList}
    return vals


def polymer_proxy_features(mol):
    ring_count = Descriptors.RingCount(mol)
    heavy = mol.GetNumHeavyAtoms()
    branched_carbons = sum(
        1 for atom in mol.GetAtoms()
        if atom.GetSymbol() == "C" and atom.GetDegree() >= 3
    )
    branching_fraction = branched_carbons / heavy if heavy else 0.0
    feats = {
        "proxy_ring_count": ring_count,
        "proxy_heavy_atom_count": heavy,
        "proxy_branching_fraction": branching_fraction,
    }
    for name, patt in FG_PATTERNS.items():
        feats[name] = len(mol.GetSubstructMatches(patt)) if patt is not None else 0
    return feats


def build_representations(smiles_list):
    mols, ok_idx = [], []
    for i, s in enumerate(smiles_list):
        m = parse_mol(s)
        if m is not None:
            mols.append(m)
            ok_idx.append(i)

    morgan_rows = [morgan_bits(m) for m in mols]
    morgan_df = pd.DataFrame(
        morgan_rows, index=ok_idx, columns=[f"morgan_{i}" for i in range(MORGAN_BITS)]
    )

    rdkit_rows = [rdkit_2d(m) for m in mols]
    rdkit_df = pd.DataFrame(rdkit_rows, index=ok_idx)
    rdkit_df = rdkit_df.replace([np.inf, -np.inf], np.nan)
    rdkit_df = rdkit_df.dropna(axis=1, how="any")

    proxy_feat_rows = [polymer_proxy_features(m) for m in mols]
    proxy_extra_df = pd.DataFrame(proxy_feat_rows, index=ok_idx)
    proxy_df = pd.concat([morgan_df, proxy_extra_df], axis=1)

    return ok_idx, morgan_df, rdkit_df, proxy_df


def run_ablation(df, smiles_col, y_col, group_col, magpie_cols, dataset_name, out_rows):
    smiles_list = df[smiles_col].tolist()
    ok_idx, morgan_df, rdkit_df, proxy_df = build_representations(smiles_list)
    print(f"[{dataset_name}] {len(ok_idx)}/{len(df)} rows parsed successfully by RDKit")

    sub = df.iloc[ok_idx].reset_index(drop=True)
    morgan_df = morgan_df.reset_index(drop=True)
    rdkit_df = rdkit_df.reset_index(drop=True)
    proxy_df = proxy_df.reset_index(drop=True)

    y = sub[y_col]
    valid_y = y.notna()
    sub = sub[valid_y].reset_index(drop=True)
    morgan_df = morgan_df[valid_y.to_numpy()].reset_index(drop=True)
    rdkit_df = rdkit_df[valid_y.to_numpy()].reset_index(drop=True)
    proxy_df = proxy_df[valid_y.to_numpy()].reset_index(drop=True)
    y = sub[y_col]
    groups = sub[group_col]

    representations = {
        "magpie_composition_only": sub[magpie_cols],
        "morgan_fingerprint": morgan_df,
        "rdkit_2d_descriptors": rdkit_df,
        "polymer_specific_proxy": proxy_df,
    }

    n_groups = groups.nunique()
    n_splits = min(5, n_groups)
    if n_splits < 2:
        print(f"[{dataset_name}] too few distinct groups ({n_groups}) for CV, skipping")
        return

    for rep_name, X in representations.items():
        for model_name in MODEL_SUBSET:
            zoo = build_model_zoo()
            model = zoo[model_name]
            oof, _ = group_kfold_oof_predict(
                lambda m=model: clone(m), X, y, groups, n_splits=n_splits
            )
            valid = ~np.isnan(oof)
            if valid.sum() < 5:
                continue
            m = full_metrics(y[valid].to_numpy(), oof[valid])
            out_rows.append(
                {
                    "dataset": dataset_name,
                    "representation": rep_name,
                    "model": model_name,
                    "n_features": X.shape[1],
                    "n_used": int(valid.sum()),
                    "MAE": m["MAE"],
                    "R2": m["R2"],
                }
            )
            print(f"  {rep_name:25s} {model_name:16s} n_feat={X.shape[1]:5d} MAE={m['MAE']:.4g} R2={m['R2']:.3f}")


results = []

print("=== Refractive index (same-dataset grouped CV) ===")
ri = pd.read_csv(f"{DATA_DIR}/refractive_index_independent_dataset.csv")
ri_magpie_cols = [c for c in ri.columns if c.startswith("magpie_")]
run_ablation(
    ri, "smiles_endcapped", "exp_refractive_index", "formula_repeat_unit",
    ri_magpie_cols, "refractive_index", results,
)

print("\n=== OpenPoly band gap (same-dataset grouped CV) ===")
op = pd.read_csv(f"{DATA_DIR}/openpoly_dataset.csv")
op_bg = op[op["bandgap_eV"].notna()].reset_index(drop=True)
op_magpie_cols = [c for c in op_bg.columns if c.startswith("magpie_")]
run_ablation(
    op_bg, "psmiles", "bandgap_eV", "formula_repeat_unit",
    op_magpie_cols, "bandgap_openpoly", results,
)

print("\nDielectric constant: no SMILES available in this pipeline for the "
      "independent dielectric-constant test set (repeat-unit formula only) "
      "-- out of scope for this ablation, confirmed, not attempted.")

out_df = pd.DataFrame(results)
out_path = f"{DATA_DIR}/table_representation_ablation_same_dataset_cv.csv"
out_df.to_csv(out_path, index=False)
print(f"\nSaved {len(out_df)} rows to {out_path}")
