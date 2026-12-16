import glob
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
KHAZANA_DIR = f"{BASE_DIR}/data/khazana_polymer_genome/extracted/Polymer-CIF"
OPENPOLY_XLSX = f"{BASE_DIR}/data/openpoly/experiment_polymer_data.xlsx"
OUT_DIR = f"{BASE_DIR}/data"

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


def magpie_features(formula_dict):
    """formula_dict: {element: count}. Returns list of 132 Magpie features, or None on failure."""
    formula_str = "".join(f"{el}{int(round(n))}" for el, n in formula_dict.items() if n > 0)
    try:
        comp = Composition(formula_str)
        return magpie.featurize(comp)
    except Exception:
        return None


# =====================================================================
# 1. Khazana / Polymer Genome — parse all 1073 CIFs
# =====================================================================
print("=== Building Khazana dataset ===")
khazana_rows = []
cif_paths = sorted(glob.glob(f"{KHAZANA_DIR}/*.cif"))
for path in cif_paths:
    text = open(path).read()

    def grab(pattern, cast=str):
        m = re.search(pattern, text)
        return cast(m.group(1)) if m else None

    formula_struct = grab(r"_chemical_formula_structural\s+(\S+)")
    formula_sum = grab(r"_chemical_formula_sum\s+'([^']+)'")
    label = grab(r"# Label:\s+(\S+)")
    cls = grab(r"# Class:\s+(\S+)")
    source = grab(r"# Source:\s+(\S+)")
    n_atoms = grab(r"# Number of atoms:\s+(\d+)", int)
    n_atom_types = grab(r"# Number of atom types:\s+(\d+)", int)
    eps_elec = grab(r"# Dielectric constant, electronic:\s+([\d.Ee+-]+)", float)
    eps_ion = grab(r"# Dielectric constant, ionic:\s+([\d.Ee+-]+)", float)
    eps_tot = grab(r"# Dielectric constant, total:\s+([\d.Ee+-]+)", float)
    gap_gga = grab(r"# Band gap at the GGA level \(eV\):\s+([\d.Ee+-]+)", float)
    gap_hse = grab(r"# Band gap at the HSE06 level \(eV\):\s+([\d.Ee+-]+)", float)
    e_atom = grab(r"# Atomization energy \(eV/atom\):\s+([\d.Ee+-]+)", float)
    cell_vol = grab(r"# Volume of the unit cell \(A\^3\):\s+([\d.Ee+-]+)", float)

    if formula_struct is None:
        print(f"  WARNING: no structural formula in {path}, skipping")
        continue

    formula_counter = parse_formula(formula_struct)
    feats = magpie_features(formula_counter)
    if feats is None:
        print(f"  WARNING: Magpie featurization failed for {path} ({formula_struct}), skipping")
        continue

    row = {
        "cif_file": path.split("/")[-1],
        "label": label,
        "class": cls,
        "source": source,
        "formula_structural": formula_struct,
        "formula_sum": formula_sum,
        "n_atoms_cell": n_atoms,
        "n_atom_types": n_atom_types,
        "dielectric_electronic": eps_elec,
        "dielectric_ionic": eps_ion,
        "dielectric_total": eps_tot,
        "refractive_index_derived": np.sqrt(eps_elec) if eps_elec is not None else None,
        "bandgap_gga_eV": gap_gga,
        "bandgap_hse06_eV": gap_hse,
        "atomization_energy_eV_per_atom": e_atom,
        "cell_volume_A3": cell_vol,
        "elements": frozenset(formula_counter.keys()),
        "_norm_comp": normalize(formula_counter),
    }
    for lbl, val in zip(MAGPIE_LABELS, feats):
        row[f"magpie_{lbl}"] = val
    khazana_rows.append(row)

khazana_df = pd.DataFrame(khazana_rows)
print(f"Khazana rows built: {len(khazana_df)} / {len(cif_paths)} CIF files")
assert khazana_df[["dielectric_total", "bandgap_gga_eV", "bandgap_hse06_eV", "atomization_energy_eV_per_atom"]].notna().all().all(), \
    "unexpected missing property in Khazana — every CIF should have the full property set"

# save a version without the helper object columns for CSV
khazana_csv = khazana_df.drop(columns=["elements", "_norm_comp"])
khazana_csv.to_csv(f"{OUT_DIR}/khazana_dataset.csv", index=False)
print(f"Wrote {OUT_DIR}/khazana_dataset.csv ({khazana_csv.shape[0]} rows x {khazana_csv.shape[1]} cols)")

# =====================================================================
# 2. OpenPoly — parse PSMILES, compute composition + Magpie features,
#    and best-match against Khazana (element-set + stoichiometry cosine)
# =====================================================================
print("\n=== Building OpenPoly dataset ===")
op_df = pd.read_excel(OPENPOLY_XLSX)
print(f"OpenPoly raw rows: {len(op_df)}")

target_cols = ["Dielectric_Constant_Electronic", "Dielectric_Constant_Ionic", "Dielectric_Constant_Total",
               "Bandgap_eV", "Refractive_Index"]
keep_mask = op_df[target_cols].notna().any(axis=1)
op_sub = op_df[keep_mask].copy()
print(f"OpenPoly rows with >=1 of the 3 target properties: {len(op_sub)}")

op_rows = []
fail = 0
for _, r in op_sub.iterrows():
    smi = r["PSMILES"]
    mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if mol is None:
        fail += 1
        continue
    formula_str = rdMolDescriptors.CalcMolFormula(mol).replace("*", "")
    formula_counter = parse_formula(formula_str)
    formula_counter = Counter({k: v for k, v in formula_counter.items() if k and k[0].isupper()})
    feats = magpie_features(formula_counter)
    if feats is None:
        fail += 1
        continue

    row = {
        "id": r["id"],
        "name": r.get("Name"),
        "psmiles": smi,
        "formula_repeat_unit": formula_str,
        "dielectric_constant_electronic": r.get("Dielectric_Constant_Electronic"),
        "dielectric_constant_ionic": r.get("Dielectric_Constant_Ionic"),
        "dielectric_constant_total": r.get("Dielectric_Constant_Total"),
        "bandgap_eV": r.get("Bandgap_eV"),
        "refractive_index": r.get("Refractive_Index"),
        "reference": r.get("Reference"),
        "elements": frozenset(formula_counter.keys()),
        "_norm_comp": normalize(formula_counter),
    }
    for lbl, val in zip(MAGPIE_LABELS, feats):
        row[f"magpie_{lbl}"] = val
    op_rows.append(row)

print(f"OpenPoly rows successfully featurized: {len(op_rows)} (RDKit/Magpie failures: {fail})")

op_full = pd.DataFrame(op_rows)

# best Khazana match per OpenPoly row (exact element-set match, best cosine similarity)
khazana_min = khazana_df[["cif_file", "label", "elements", "_norm_comp"]]
best_label, best_file, best_cos, elem_match = [], [], [], []
for _, r in op_full.iterrows():
    op_elems = r["elements"]
    best_sim, b_label, b_file = 0.0, None, None
    for _, kh in khazana_min.iterrows():
        if kh["elements"] != op_elems:
            continue
        sim = cosine_sim(r["_norm_comp"], kh["_norm_comp"])
        if sim > best_sim:
            best_sim, b_label, b_file = sim, kh["label"], kh["cif_file"]
    best_label.append(b_label)
    best_file.append(b_file)
    best_cos.append(best_sim)
    elem_match.append(best_sim > 0.0)

op_full["best_khazana_match_label"] = best_label
op_full["best_khazana_match_file"] = best_file
op_full["khazana_composition_cosine_sim"] = best_cos
op_full["khazana_element_set_match"] = elem_match
op_full["khazana_near_exact_stoichiometry"] = op_full["khazana_composition_cosine_sim"] >= 0.99

op_csv = op_full.drop(columns=["elements", "_norm_comp"])
op_csv.to_csv(f"{OUT_DIR}/openpoly_dataset.csv", index=False)
print(f"Wrote {OUT_DIR}/openpoly_dataset.csv ({op_csv.shape[0]} rows x {op_csv.shape[1]} cols)")

# =====================================================================
# 3. Quick summary per overlap tier, per target property
# =====================================================================
print("\n=== Summary: OpenPoly rows per property x overlap tier ===")
prop_cols = {"dielectric_constant_total": "dielectric", "bandgap_eV": "bandgap", "refractive_index": "refractive_index"}
for col, tag in prop_cols.items():
    sub = op_csv[op_csv[col].notna()]
    n = len(sub)
    elem = sub["khazana_element_set_match"].sum()
    near = sub["khazana_near_exact_stoichiometry"].sum()
    print(f"{tag}: n={n}, element-set match={elem} ({elem/n:.1%}), near-exact stoichiometry={near} ({near/n:.1%})")
