"""
Builds the full per-record provenance audit of
all 111 OpenPoly band-gap records used as the zero-shot external test set
for band gap.

Honest-provenance note (do not weaken): the raw redistributed file this
project reads, data/openpoly/experiment_polymer_data.xlsx, carries NO
per-record experimental-vs-computational classification column and NO
per-record measurement/calculation-technique column. Its only provenance
field is "Reference", and for every one of the 111 band-gap rows that
field holds the SAME URL, https://www.nature.com/articles/s43246-024-00708-9,
which Crossref confirms is Gupta et al. 2024, "Data extraction from
polymer literature using large language models," Commun. Mater. 5, 269
-- i.e. a
pointer to the LLM literature-mining pipeline paper that assembled the
dataset, not to each record's own original primary-literature source.
No per-record original citation is recoverable from the data on disk.
Table S9 reports this honestly rather than inventing a technique or an
experimental/computational split OpenPoly's own redistributed data does
not provide.
"""
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_DIR = BASE_DIR
DATA_DIR = f"{PAPER_DIR}/data"

GUPTA_URL = "https://www.nature.com/articles/s43246-024-00708-9"
GUPTA_CITE = "Gupta et al. 2024, Commun. Mater. 5, 269 (LLM extraction pipeline paper; not original per-record source)"

df = pd.read_csv(f"{DATA_DIR}/openpoly_dataset.csv")
bg = df[df["bandgap_eV"].notna()].copy()
assert len(bg) == 111, f"expected 111 band-gap records, found {len(bg)}"

rows = []
for _, r in bg.iterrows():
    ref = r["reference"]
    if ref == GUPTA_URL:
        ref_out = GUPTA_CITE
    else:
        ref_out = f"not available ({ref})" if pd.notna(ref) else "not available"

    if bool(r["khazana_element_set_match"]):
        reason = "included: band-gap value present; shares an element set with a Khazana structure (element-set-overlap tier)"
    else:
        reason = "included in full 111-record band-gap set, but excluded from the element-set-overlap tier (no shared element set with any Khazana structure)"

    rows.append({
        "polymer_name": r["name"],
        "structure_or_smiles": r["psmiles"],
        "reported_bandgap_eV": round(float(r["bandgap_eV"]), 4),
        "experimental_or_computational_classification": "not available -- OpenPoly's redistributed data carries no per-record experimental/computational flag",
        "measurement_or_calculation_technique": "not available -- no technique field in the source data",
        "original_reference_or_doi": ref_out,
        "khazana_best_match_label": r["best_khazana_match_label"] if pd.notna(r["best_khazana_match_label"]) else "none",
        "khazana_match_composition_cosine_similarity": round(float(r["khazana_composition_cosine_sim"]), 4),
        "near_exact_match_flag": bool(r["khazana_near_exact_stoichiometry"]),
        "reason_for_inclusion_or_exclusion": reason,
    })

out = pd.DataFrame(rows)
out_path = f"{DATA_DIR}/si_table_s9_openpoly_bandgap_provenance.csv"
out.to_csv(out_path, index=False)

n_elem = int(out["near_exact_match_flag"].sum())
n_overlap = int(bg["khazana_element_set_match"].sum())
print(f"Wrote {out_path}: {len(out)} records")
print(f"  element-set overlap: {n_overlap}/{len(out)} ({100*n_overlap/len(out):.0f}%)")
print(f"  near-exact stoichiometry: {n_elem}/{len(out)} ({100*n_elem/len(out):.0f}%)")
print(f"  all 111 records trace only to: {GUPTA_CITE}")
print("  zero records have a recoverable per-record original primary-literature citation")
print("  zero records carry an experimental-vs-computational classification in the source data")
