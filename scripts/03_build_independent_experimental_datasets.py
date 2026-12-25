import os
import re
from collections import Counter

import numpy as np
import pandas as pd
from pymatgen.core import Composition
from matminer.featurizers.composition import ElementProperty
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_DIR = BASE_DIR
IND_DIR = f"{PAPER_DIR}/data/independent_experimental"

magpie = ElementProperty.from_preset("magpie")
MAGPIE_LABELS = magpie.feature_labels()


def parse_formula(formula_str):
    formula_str = formula_str.replace(" ", "")
    tokens = re.findall(r"([A-Z][a-z]?)(\d*)", formula_str)
    c = Counter()
    for el, num in tokens:
        if not el:
            continue
        c[el] += int(num) if num else 1
    return c


def normalize(counter):
    total = sum(counter.values())
    return {} if total == 0 else {k: v / total for k, v in counter.items()}


def cosine_sim(a, b):
    keys = set(a) | set(b)
    dot = sum(a.get(k, 0.0) * b.get(k, 0.0) for k in keys)
    na = sum(v * v for v in a.values()) ** 0.5
    nb = sum(v * v for v in b.values()) ** 0.5
    return 0.0 if na == 0 or nb == 0 else dot / (na * nb)


def magpie_features(formula_dict):
    formula_str = "".join(f"{el}{int(round(n))}" for el, n in formula_dict.items() if n > 0)
    try:
        return magpie.featurize(Composition(formula_str))
    except Exception:
        return None


# ---- Khazana (for overlap matching) ----
khazana_df = pd.read_csv(f"{PAPER_DIR}/data/khazana_dataset.csv")
khazana_df["_formula_counter"] = khazana_df["formula_structural"].apply(parse_formula)
khazana_df["_elements"] = khazana_df["_formula_counter"].apply(lambda c: frozenset(c.keys()))
khazana_df["_norm"] = khazana_df["_formula_counter"].apply(normalize)


def best_khazana_match(formula_counter):
    elems = frozenset(formula_counter.keys())
    norm = normalize(formula_counter)
    best_sim, best_label, best_file = 0.0, None, None
    for _, kh in khazana_df.iterrows():
        if kh["_elements"] != elems:
            continue
        sim = cosine_sim(norm, kh["_norm"])
        if sim > best_sim:
            best_sim, best_label, best_file = sim, kh["label"], kh["cif_file"]
    return best_sim, best_label, best_file


# =====================================================================
# 1. Dielectric constant replacement (ACS Materials Au 2024, 71 polymers)
# =====================================================================
print("=== Dielectric constant (ACS Materials Au 2024) ===")
di = pd.read_csv(f"{IND_DIR}/acsmaterialsau2024_dielectric.csv")
rows = []
for _, r in di.iterrows():
    formula_str = r["repeat_unit_formula"]
    if pd.isna(formula_str) or not isinstance(formula_str, str) or formula_str.strip() == "":
        continue
    fc = parse_formula(formula_str)
    feats = magpie_features(fc)
    if feats is None:
        print(f"  Magpie failed for idx {r['idx']} ({r['polymer_name']}, {formula_str})")
        continue
    sim, label, cfile = best_khazana_match(fc)
    row = {
        "idx": r["idx"],
        "polymer_name": r["polymer_name"],
        "exp_dielectric_constant": r["exp_dielectric_constant"],
        "set": r["set"],
        "repeat_unit_formula": formula_str,
        "formula_verified": r["formula_verified"],
        "khazana_composition_cosine_sim": sim,
        "best_khazana_match_label": label,
        "best_khazana_match_file": cfile,
        "khazana_element_set_match": sim > 0.0,
        "khazana_near_exact_stoichiometry": sim >= 0.99,
    }
    for lbl, val in zip(MAGPIE_LABELS, feats):
        row[f"magpie_{lbl}"] = val
    rows.append(row)

di_out = pd.DataFrame(rows)
di_out.to_csv(f"{PAPER_DIR}/data/dielectric_independent_dataset.csv", index=False)
print(f"Rows with usable formula: {len(di_out)} / {len(di)}")
print(f"  verified formula: {(di_out['formula_verified']=='yes').sum()}, unverified: {(di_out['formula_verified']=='no').sum()}")
n = len(di_out)
print(f"  element-set match with Khazana: {di_out['khazana_element_set_match'].sum()} ({di_out['khazana_element_set_match'].sum()/n:.1%})")
print(f"  near-exact stoichiometry: {di_out['khazana_near_exact_stoichiometry'].sum()} ({di_out['khazana_near_exact_stoichiometry'].sum()/n:.1%})")

# =====================================================================
# 2. Refractive index replacement (Molecules 2020, 266 polymers, real SMILES)
# =====================================================================
print("\n=== Refractive index (Molecules 2020, Erickson/Ngangong/Rasulev) ===")
ri = pd.read_csv(f"{IND_DIR}/molecules2020_refractive_index.csv")
rows = []
fail = 0
capping_audit_rows = []
for _, r in ri.iterrows():
    smi = r["smiles_endcapped"]
    mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if mol is None:
        fail += 1
        continue
    # --- H-capping correction ---
    # `smiles_endcapped` is, by the source paper's own stated convention (and by
    # this column's own name), a single repeat-unit fragment with its two open
    # polymer-backbone valences saturated by exactly one hydrogen each so that it
    # parses as a valid standalone molecule. RDKit's literal formula therefore
    # always carries exactly two more H atoms than the true repeat-unit formula
    # (verified empirically against every polymer in this dataset whose true
    # repeat-unit formula is independently known from the
    # dielectric-constant table: polyethylene SMILES "CC" -> naive C2H6, true
    # repeat unit C2H4; polypropylene "CCC" -> naive C3H8, true C3H6; PTFE
    # "C(C(F)F)(F)F" -> naive C2H2F4, true C2F4; poly(4-methyl-1-pentene) "CCCC(C)C" -> naive C6H14, true C6H12;
    # every case checked differs by exactly 2 H). Every row in this file has a
    # naive H count of >=2 (checked separately), so this correction never goes
    # negative. This affects composition, Magpie descriptors, and the
    # composition-overlap/similarity comparison against Khazana for every row;
    # it does NOT affect the OpenPoly or dielectric-constant independent
    # datasets, which use explicit polymer-attachment ([*]) SMILES notation and
    # literal repeat-unit formulas respectively, neither of which carries this
    # artifact (confirmed separately).
    formula_str_naive = rdMolDescriptors.CalcMolFormula(mol).replace("*", "")
    fc_naive = parse_formula(formula_str_naive)
    fc_naive = Counter({k: v for k, v in fc_naive.items() if k and k[0].isupper()})
    fc = Counter(fc_naive)
    fc["H"] = fc.get("H", 0) - 2
    if fc["H"] <= 0:
        del fc["H"]
    formula_str = "".join(f"{el}{int(n)}" for el, n in sorted(fc.items()) if n > 0)
    capping_audit_rows.append({
        "idx": r["idx"], "polymer_name": r["polymer_name"], "smiles_endcapped": smi,
        "naive_formula_h_capped": formula_str_naive, "corrected_formula_repeat_unit": formula_str,
        "h_atoms_removed": 2,
    })
    feats = magpie_features(fc)
    if feats is None:
        fail += 1
        continue
    sim, label, cfile = best_khazana_match(fc)
    row = {
        "idx": r["idx"],
        "polymer_name": r["polymer_name"],
        "smiles_endcapped": smi,
        "formula_repeat_unit": formula_str,
        "formula_repeat_unit_naive_h_capped": formula_str_naive,
        "exp_refractive_index": r["exp_refractive_index"],
        "set": r["set"],
        "khazana_composition_cosine_sim": sim,
        "best_khazana_match_label": label,
        "best_khazana_match_file": cfile,
        "khazana_element_set_match": sim > 0.0,
        "khazana_near_exact_stoichiometry": sim >= 0.99,
    }
    for lbl, val in zip(MAGPIE_LABELS, feats):
        row[f"magpie_{lbl}"] = val
    rows.append(row)

pd.DataFrame(capping_audit_rows).to_csv(f"{PAPER_DIR}/data/refractive_index_h_capping_audit.csv", index=False)
n_changed = sum(1 for rr in capping_audit_rows if rr["naive_formula_h_capped"] != rr["corrected_formula_repeat_unit"])
print(f"H-capping audit: {n_changed} / {len(capping_audit_rows)} rows corrected (all rows, by construction; "
      f"wrote data/refractive_index_h_capping_audit.csv)")

ri_out = pd.DataFrame(rows)
ri_out.to_csv(f"{PAPER_DIR}/data/refractive_index_independent_dataset.csv", index=False)
print(f"Rows successfully featurized: {len(ri_out)} / {len(ri)} (RDKit/Magpie failures: {fail})")
n = len(ri_out)
print(f"  element-set match with Khazana: {ri_out['khazana_element_set_match'].sum()} ({ri_out['khazana_element_set_match'].sum()/n:.1%})")
print(f"  near-exact stoichiometry: {ri_out['khazana_near_exact_stoichiometry'].sum()} ({ri_out['khazana_near_exact_stoichiometry'].sum()/n:.1%})")
