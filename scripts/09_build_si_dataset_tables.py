"""
Builds full per-record reference tables for the two literature-compiled
independent experimental datasets used here (dielectric constant and
refractive index): every row, its real value, and a reference marker
tying it back to its original data source. Also writes a plain-text
bibliography fragment listing the original sources for every dataset
used in this project (the Khazana/Polymer Genome database, OpenPoly,
the two independent experimental sources, and their own two underlying
handbook sources for the dielectric-constant data).
"""
import os

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = f"{BASE_DIR}/data"
TABLES_DIR = f"{BASE_DIR}/tables"
os.makedirs(TABLES_DIR, exist_ok=True)

# =====================================================================
# Bibliography entries for the real data sources used in this project
# =====================================================================
bib_entries = """Data-source references:

1. T. D. Huan, A. Mannodi-Kanakkithodi, C. Kim, V. Sharma, G. Pilania, R. Ramprasad,
   A polymer dataset for accelerated property prediction and design. Sci. Data 2016, 3, 160012.

2. J.-F. Wang, Y.-B. Sun, Q.-T. Chen, F.-F. Ji, Y.-Y. Song, M.-Y. Ruan, Y. Wang,
   OpenPoly: a polymer database empowering benchmarking and multi-property predictions.
   Chin. J. Polym. Sci. 2025, 43, 1749-1760.

3. S. Gupta, A. Mahmood, P. Shetty, A. Adeboye, R. Ramprasad,
   Data extraction from polymer literature using large language models.
   Commun. Mater. 2024, 5, 269.

4. Y. Zhuravskyi, K. Iduoku, M. E. Erickson, A. Karuth, D. Usmanov, G. Casanola-Martin,
   M. N. Sayfiyev, D. A. Ziyaev, Z. Smanova, A. Mikolajczyk, B. Rasulev,
   Quantitative structure-permittivity relationship study of a series of polymers.
   ACS Mater. Au 2024, 4, 195-203.

5. M. E. Erickson, M. Ngangong, B. Rasulev,
   A refractive index study of a diverse set of polymeric materials by QSPR with
   quantum-chemical and additive descriptors. Molecules 2020, 25, 3772.

6. J. Bicerano, Prediction of Polymer Properties, 1st ed.; Marcel Dekker: New York, 1996.

7. C. C. Ku, R. Liepins, Electrical Properties of Polymers: Chemical Principles;
   Hanser: Munich, 1987.
"""
with open(f"{TABLES_DIR}/bibliography_data_sources.txt", "w") as f:
    f.write(bib_entries)
print("Wrote tables/bibliography_data_sources.txt")

# =====================================================================
# Reference table: full dielectric-constant dataset
# =====================================================================
di = pd.read_csv(f"{DATA_DIR}/dielectric_independent_dataset.csv")
di_si = di[["idx", "polymer_name", "repeat_unit_formula", "exp_dielectric_constant", "formula_verified", "set"]].copy()
di_si["reference"] = "ref. 4 (compiled from refs. 6-7)"
di_si.to_csv(f"{TABLES_DIR}/si_dataset_dielectric_full.csv", index=False)

GREEK_MAP = {"α": "ALPHATOKEN", "β": "BETATOKEN", "ω": "OMEGATOKEN",
             "γ": "GAMMATOKEN", "δ": "DELTATOKEN", "′": "'"}
GREEK_TEX = {"ALPHATOKEN": r"$\alpha$", "BETATOKEN": r"$\beta$", "OMEGATOKEN": r"$\omega$",
             "GAMMATOKEN": r"$\gamma$", "DELTATOKEN": r"$\delta$"}


def escape_latex(s):
    s = str(s)
    for g, token in GREEK_MAP.items():
        s = s.replace(g, token)
    for a, b in [("\\", r"\textbackslash{}"), ("_", r"\_"), ("#", r"\#"), ("%", r"\%"),
                 ("&", r"\&"), ("$", r"\$"), ("^", r"\^{}"), ("{", r"\{"), ("}", r"\}")]:
        s = s.replace(a, b)
    for token, tex in GREEK_TEX.items():
        s = s.replace(token, tex)
    return s


rows_tex = []
for _, r in di_si.iterrows():
    formula = r["repeat_unit_formula"] if pd.notna(r["repeat_unit_formula"]) else "--"
    verified = "yes" if r["formula_verified"] == "yes" else "\\textit{unverified}"
    set_label = str(r["set"]).replace("_", " ")
    rows_tex.append(
        f"{int(r['idx'])} & {escape_latex(r['polymer_name'])} & {formula} & {r['exp_dielectric_constant']:.3g} & "
        f"{verified} & {set_label} & {r['reference']} \\\\"
    )
dielectric_table_tex = (
    "\\begin{longtable}{p{0.5cm} p{4.0cm} p{2.0cm} p{1.4cm} p{1.5cm} p{1.8cm} p{3.0cm}}\n"
    "\\caption{Every record in the independent, real experimental dielectric-constant dataset used "
    "as the zero-shot transfer target for that property (71 polymers; 3 of them flagged by the "
    "source itself as statistical outliers are retained here, tagged, not dropped). "
    "\\label{tab:si_dielectric_full}} \\\\\n"
    "\\hline\n"
    "\\textbf{\\#} & \\textbf{Polymer name} & \\textbf{Repeat-unit formula} & \\textbf{$\\epsilon$ (exp.)} & "
    "\\textbf{Formula verified} & \\textbf{Set} & \\textbf{Reference} \\\\\n"
    "\\hline\n\\endfirsthead\n"
    "\\hline\n\\textbf{\\#} & \\textbf{Polymer name} & \\textbf{Repeat-unit formula} & \\textbf{$\\epsilon$ (exp.)} & "
    "\\textbf{Formula verified} & \\textbf{Set} & \\textbf{Reference} \\\\\n\\hline\n\\endhead\n"
    + "\n".join(rows_tex) +
    "\n\\hline\n\\end{longtable}\n"
)
with open(f"{TABLES_DIR}/si_dataset_dielectric_full.tex", "w") as f:
    f.write(dielectric_table_tex)
print(f"Wrote tables/si_dataset_dielectric_full.csv and .tex ({len(di_si)} rows)")

# =====================================================================
# Reference table: full refractive-index dataset
# =====================================================================
ri = pd.read_csv(f"{DATA_DIR}/refractive_index_independent_dataset.csv")
ri_si = ri[["idx", "polymer_name", "smiles_endcapped", "exp_refractive_index", "set"]].copy()
ri_si["reference"] = "ref. 5"
ri_si.to_csv(f"{TABLES_DIR}/si_dataset_refractive_index_full.csv", index=False)

rows_tex2 = []
for _, r in ri_si.iterrows():
    smi = escape_latex(r["smiles_endcapped"])
    name = escape_latex(r["polymer_name"])
    rows_tex2.append(
        f"{int(r['idx'])} & {name} & \\texttt{{{smi}}} & {r['exp_refractive_index']:.4g} & {r['set']} & {r['reference']} \\\\"
    )
ri_table_tex = (
    "\\begin{longtable}{p{0.6cm} p{3.6cm} p{4.6cm} p{1.4cm} p{1.5cm} p{1.8cm}}\n"
    "\\caption{Every record in the independent, real experimental refractive-index dataset used "
    f"as the zero-shot transfer target for that property ({len(ri_si)} polymers, real SMILES). "
    "\\label{tab:si_refractive_index_full}} \\\\\n"
    "\\hline\n"
    "\\textbf{\\#} & \\textbf{Polymer name} & \\textbf{Repeat-unit SMILES} & \\textbf{$n$ (exp.)} & "
    "\\textbf{Set} & \\textbf{Reference} \\\\\n"
    "\\hline\n\\endfirsthead\n"
    "\\hline\n\\textbf{\\#} & \\textbf{Polymer name} & \\textbf{Repeat-unit SMILES} & \\textbf{$n$ (exp.)} & "
    "\\textbf{Set} & \\textbf{Reference} \\\\\n\\hline\n\\endhead\n"
    + "\n".join(rows_tex2) +
    "\n\\hline\n\\end{longtable}\n"
)
with open(f"{TABLES_DIR}/si_dataset_refractive_index_full.tex", "w") as f:
    f.write(ri_table_tex)
print(f"Wrote tables/si_dataset_refractive_index_full.csv and .tex ({len(ri_si)} rows)")

print("\nDone. Both full per-record reference tables and the data-source bibliography fragment are ready in tables/.")
