# Data sources

## Training set construction (requires raw inputs not redistributed here)

`02_build_datasets.py` reads two external archives, expected under
`data/`:

1. **Khazana / Polymer Genome database** -- the public polymer dataset of
   Huan et al., *Sci. Data* 2016, 3, 160012
   (archived at Dryad, DOI 10.5061/dryad.5ht3n). It ships as a set of per-structure
   CIF files, each carrying composition, DFT-computed dielectric
   constant, band gap (GGA and HSE06), and atomization energy in its
   header comments. Download the `Polymer-CIF` archive and extract it to
   `data/khazana_polymer_genome/extracted/Polymer-CIF/` (one `.cif` file
   per structure, 1073 total).
2. **OpenPoly** -- Wang et al., *Chin. J. Polym. Sci.* 2025, 43,
   1749-1760 (`https://github.com/wjfwzzc/OpenPoly`, or the paper's own
   supplementary data). Used here only for its real, literature-reported
   band-gap column. Download `experiment_polymer_data.xlsx` to
   `data/openpoly/experiment_polymer_data.xlsx`.

## Independent experimental test sets

`03_build_independent_experimental_datasets.py` reads two more external
tables, expected under `data/independent_experimental/`:

3. **Dielectric constant (71 polymers)** -- compiled in Zhuravskyi et al.,
   *ACS Mater. Au* 2024, 4, 195-203, from two underlying handbook
   sources (Bicerano, *Prediction of Polymer Properties*, 1996; Ku and
   Liepins, *Electrical Properties of Polymers*, 1987). Expected as
   `data/independent_experimental/acsmaterialsau2024_dielectric.csv`
   with columns `idx`, `polymer_name`, `repeat_unit_formula`,
   `exp_dielectric_constant`, `set`, `formula_verified`.
4. **Refractive index (266 polymers, real SMILES)** -- Erickson,
   Ngangong, and Rasulev, *Molecules* 2020, 25, 3772. Expected as
   `data/independent_experimental/molecules2020_refractive_index.csv`
   with columns `idx`, `polymer_name`, `smiles_endcapped`,
   `exp_refractive_index`, `set`.

These are real, independently reported experimental values, not
recomputed or predicted quantities, and are kept entirely separate from
the DFT-computed training labels.

## Already-processed data (included directly in this repository)

The following, already-built outputs of the scripts above are included
directly under `data/`, so every downstream script (`04`-`09`) can be
run without first re-downloading and re-extracting the raw archives:

- `khazana_dataset.csv` -- the full 1073-row training table (composition,
  Magpie descriptors, and the four DFT-computed target properties).
- `openpoly_dataset.csv` -- the parsed OpenPoly table with its own
  Magpie descriptors and Khazana-overlap flags.
- `dielectric_independent_dataset.csv`,
  `refractive_index_independent_dataset.csv` -- the two independent,
  real-measured test sets with their own Magpie descriptors and
  Khazana-overlap flags.
- `results_in_distribution_metrics.csv`, `results_in_distribution_bootstrap.csv`,
  `results_ood_zeroshot_metrics.csv`, `results_ood_bootstrap.csv`,
  `results_fit_times.csv` -- the saved benchmark results that the later
  analysis and figure scripts read directly.
