"""
Checks how much repeat-unit composition overlap exists between the two
source databases (the DFT-computed training set and the real-measured
database used for part of the cross-database comparison), using a
cosine-similarity match on normalized elemental composition vectors.
"""
import glob
import os
import re
from collections import Counter

import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KHAZANA_DIR = f"{BASE_DIR}/data/khazana_polymer_genome/extracted/Polymer-CIF"
OPENPOLY_XLSX = f"{BASE_DIR}/data/openpoly/experiment_polymer_data.xlsx"


def parse_formula(formula_str):
    """Parse a simple 'H10C6O5' or 'H10 C6 O5' style formula into a Counter."""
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
    if total == 0:
        return {}
    return {k: v / total for k, v in counter.items()}


def cosine_sim(a, b):
    keys = set(a) | set(b)
    dot = sum(a.get(k, 0.0) * b.get(k, 0.0) for k in keys)
    na = sum(v * v for v in a.values()) ** 0.5
    nb = sum(v * v for v in b.values()) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


# ---- Source 1: parse repeat-unit composition from each CIF's structural formula ----
khazana_records = []
for path in sorted(glob.glob(f"{KHAZANA_DIR}/*.cif")):
    text = open(path).read()
    m = re.search(r"_chemical_formula_structural\s+(\S+)", text)
    label_m = re.search(r"# Label:\s+(\S+)", text)
    cls_m = re.search(r"# Class:\s+(\S+)", text)
    if not m:
        continue
    formula = parse_formula(m.group(1))
    khazana_records.append(
        {
            "file": path.split("/")[-1],
            "label": label_m.group(1) if label_m else None,
            "class": cls_m.group(1) if cls_m else None,
            "formula": formula,
            "elements": frozenset(formula.keys()),
            "norm": normalize(formula),
        }
    )

print(f"Source 1 structures parsed: {len(khazana_records)}")

# ---- Source 2: parse repeat-unit composition from PSMILES via RDKit ----
df = pd.read_excel(OPENPOLY_XLSX)

target_cols = {
    "Dielectric_Constant_Total": "dielectric",
    "Bandgap_eV": "bandgap",
    "Refractive_Index": "refractive_index",
}

openpoly_records = []
parse_fail = 0
for _, row in df.iterrows():
    smi = row["PSMILES"]
    if not isinstance(smi, str):
        continue
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        parse_fail += 1
        continue
    formula_str = rdMolDescriptors.CalcMolFormula(mol)
    # CalcMolFormula includes dummy atoms as '*' sometimes; strip non-element tokens
    formula_str_clean = formula_str.replace("*", "")
    formula = parse_formula(formula_str_clean)
    # drop dummy/zero-count artifacts
    formula = Counter({k: v for k, v in formula.items() if k and k[0].isupper()})
    openpoly_records.append(
        {
            "id": row["id"],
            "formula": formula,
            "elements": frozenset(formula.keys()),
            "norm": normalize(formula),
            "has_dielectric": pd.notna(row.get("Dielectric_Constant_Total")),
            "has_bandgap": pd.notna(row.get("Bandgap_eV")),
            "has_refractive": pd.notna(row.get("Refractive_Index")),
        }
    )

print(f"Source 2 rows total: {len(df)}; parsed OK: {len(openpoly_records)}; RDKit parse failures: {parse_fail}")

# ---- Fine-grained match: best cosine similarity of normalized composition vector ----
khazana_by_element_set = khazana_records

best_match_cache = {}


def best_match_for_openpoly_row(op_rec):
    best_sim = 0.0
    best_khaz = None
    op_elems = op_rec["elements"]
    for kh in khazana_by_element_set:
        # quick filter: require element sets to be equal (strict) for the "near-exact" tier
        if kh["elements"] != op_elems:
            continue
        sim = cosine_sim(op_rec["norm"], kh["norm"])
        if sim > best_sim:
            best_sim = sim
            best_khaz = kh["label"]
    return best_sim, best_khaz


results = {"dielectric": [], "bandgap": [], "refractive_index": []}
tag_map = {"dielectric": "has_dielectric", "bandgap": "has_bandgap", "refractive_index": "has_refractive"}

for op_rec in openpoly_records:
    sim, match_label = best_match_for_openpoly_row(op_rec)
    for tag, flagcol in tag_map.items():
        if op_rec[flagcol]:
            results[tag].append(sim)

print()
print("=== Fine-grained (element-set-exact + composition-cosine) overlap results ===")
for tag, sims in results.items():
    n = len(sims)
    if n == 0:
        continue
    near_exact = sum(1 for s in sims if s >= 0.99)
    strong = sum(1 for s in sims if s >= 0.90)
    any_elem_match = sum(1 for s in sims if s > 0.0)
    print(
        f"{tag}: n={n} | element-set match (any composition sim>0)={any_elem_match} "
        f"({any_elem_match/n:.1%}) | composition cosine>=0.90={strong} ({strong/n:.1%}) "
        f"| composition cosine>=0.99 (near-exact stoichiometry)={near_exact} ({near_exact/n:.1%})"
    )
