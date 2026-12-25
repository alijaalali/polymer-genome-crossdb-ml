# Cross-database benchmarking of machine-learning polymer-property prediction against real experimental data

Scripts used to build a multi-model benchmark of polymer dielectric
constant, refractive index, band gap, and atomization energy prediction
from composition descriptors, trained entirely on a public DFT-computed
polymer database, and then tested -- unmodified -- against independently
reported real experimental measurements, to check whether DFT-trained
predictions hold up against reality. A large diagnostic and robustness
suite accompanies the core benchmark: sensitivity analysis, attribution
methods, uncertainty quantification, representation analysis, learning
curves, robustness and leakage checks, bias-variance decomposition,
hyperparameter sensitivity, a cost/accuracy frontier, an ensemble
committee blend, a multi-task network comparison, an applicability-domain
check, and additional data-splitting protocols.

See `data/sources.md` for exactly where to obtain the raw input data
(not redistributed here in full) and how to lay it out under `data/`.
The processed, analysis-ready tables this pipeline actually trains and
tests on are included directly in `data/`.

## Pipeline order

1. `01_composition_overlap_check.py` -- checks how much repeat-unit
   composition overlap exists between the DFT training database and the
   literature database used for the band-gap comparison, using a
   cosine-similarity match on normalized elemental composition vectors.
2. `02_build_datasets.py` -- parses the raw CIF archive and the
   literature spreadsheet into two clean, feature-ready tables, with
   Magpie composition descriptors computed for every entry.
3. `03_build_independent_experimental_datasets.py` -- builds the two
   independent, real-measured test sets (dielectric constant and
   refractive index) with the same composition descriptors, matched
   back against the training database for overlap bookkeeping.
4. `04_train_benchmark.py` -- trains sixteen regressor families under
   composition-grouped 5-fold cross-validation (in-distribution) and
   evaluates the same trained models, unmodified, against the three
   independent real-measured datasets (zero-shot transfer), plus a
   composition-only vs. composition-and-structural feature ablation.
5. `05_full_analysis_suite.py` -- the full diagnostic suite: Sobol
   sensitivity, SHAP/permutation/LIME attribution, partial dependence,
   bootstrap uncertainty quantification, PCA/t-SNE/UMAP representation
   analysis, learning curves, noise-injection robustness, a leakage and
   confounder check, subgroup and failure-mode analysis, bias-variance
   decomposition, a hyperparameter sweep, the Pareto cost/accuracy
   frontier, a committee ensemble blend, a multi-task network ablation,
   a Williams/leverage applicability-domain check, Cook's-distance
   influence cleaning, and three extra data-splitting protocols.
6. `06_fix_source_holdout_protocol.py` -- a corrected rerun of the
   literature-source-holdout split from script 05 after fixing a sort
   direction bug in the rare-source selection.
7. `07_compute_extended_raw_data.py` -- computes additional per-point
   and per-model data used only by the figures (Taylor-diagram
   statistics, full SHAP arrays, feature correlation matrices, per-source
   bias calibration, an influence-cleaning refit comparison, and
   dataset-composition counts).
8. `08_build_all_figures.py` -- the full figure set built from the
   results and tables saved above: the study-design schematic, parity
   plots, the model comparison bars, attribution and SHAP plots,
   representation plots, the Williams plot, learning curves, the Pareto
   frontier, the Taylor diagram, and more.
9. `09_build_si_dataset_tables.py` -- builds full per-record reference
   tables for the two independent experimental datasets, plus a
   plain-text bibliography fragment for the original data sources.
10. `10_build_si_ood_table.py` -- builds the complete zero-shot
    external-transfer benchmark table, all sixteen model families and
    both composition-overlap tiers, from the results written by script
    04.
11. `11_build_si_refractive_index_table.py` -- builds the full
    per-record reference table for the independent refractive-index
    dataset, with each polymer's best-matching training-set composition
    cosine similarity.
12. `12_build_si_ablation_table.py` -- builds the complete feature-group
    ablation table, all sixteen models and all four properties, from the
    results written by script 05.
13. `13_cumulative_error_plot.py` -- builds the empirical cumulative-error
    distribution for each property's best external zero-shot model, from
    the models saved by script 04 (pure post-processing, no retraining).
14. `14_shap_interaction_heatmap.py` -- builds the SHAP pairwise
    feature-interaction-value heatmap for band gap (the one property
    whose headline attribution model, XGBoost, supports native
    interaction decomposition).
15. `15_replot_pareto_categories.py` -- replots the cost/accuracy
    (Pareto) frontier with model-family colors and a legend (five broad
    families instead of one entry per model), for readability.
16. `16_sensitivity_cone_plot.py` -- a 3D cone ("corn"-spike) rendering
    of each property's top-five Sobol total-order sensitivity indices,
    one panel per property.
17. `17_smiles_capping_audit_and_similarity.py` -- audits every
    SMILES-to-repeat-unit-composition conversion for a hydrogen
    end-capping artifact, corrects it, adds a Morgan-fingerprint
    Tanimoto connectivity-similarity measure alongside the existing
    composition-cosine measure, and reports external transfer accuracy
    separately for structurally corroborated versus composition-only
    matched subsets.
18. `18_openpoly_bandgap_provenance.py` -- builds a full per-record
    provenance audit of the external band-gap dataset (reported
    classification, technique, source reference, and Khazana match for
    every record).
19. `19_robustness_statistics_batch.py` -- per-algorithm internal-vs-
    external transferability, a full rank-correlation and calibration-
    skill battery, a held-out-corrected per-source bias check,
    leave-one-major-source-out and source-balanced error, an extended
    applicability-domain analysis (effective rank, nearest-neighbor
    distance), external-test-set baselines, and an uncertainty-
    quantification battery (bootstrapped rank-correlation confidence
    intervals, an abstention test, split-conformal prediction).
20. `20_representation_ablation.py` -- compares composition-only
    (Magpie), Morgan-fingerprint, RDKit 2D-descriptor, and a combined
    polymer-specific proxy representation under cross-validation on
    each external test set's own structures.
21. `21_sensitivity_barchart.py` -- an alternative sensitivity figure:
    horizontal bar charts of Sobol total-order indices with an
    uncertainty estimate on each bar, in place of the 3D cone rendering.
22. `22_nested_cv_check.py` -- a real nested grouped cross-validation
    check of the fixed-hyperparameter configuration used throughout the
    rest of the benchmark, for the single best-performing model per
    property.
23. `23_attribution_fold_stability.py` -- fits each composition-grouped
    cross-validation fold's own model for two representative model
    families and compares each fold's top-5 native feature-importance
    ranking against the full-data ranking and against every other fold,
    reporting real fold-to-fold attribution stability rather than
    assuming it.

`common_protocols.py`, `metrics_full.py`, and `plot_style.py` are shared
modules used by several of the scripts above (the model zoo and
splitting helpers, the full regression metric suite, and the shared
plotting style, respectively).

## Data

- `data/khazana_dataset.csv` -- 1073 polymer structures, composition and
  Magpie descriptors, and four DFT-computed target properties
  (dielectric constant, refractive index, band gap, atomization energy).
- `data/openpoly_dataset.csv` -- the parsed OpenPoly table, used here for
  its real, literature-reported band-gap values.
- `data/dielectric_independent_dataset.csv`,
  `data/refractive_index_independent_dataset.csv` -- the two independent,
  real experimental test sets used for the zero-shot transfer check.
- `data/results_*.csv` -- the saved benchmark results (in-distribution
  and out-of-distribution metrics, bootstrap confidence intervals, and
  fit times) that the analysis and figure scripts read directly.
- `data/sources.md` -- exactly where the raw input data came from and
  how to re-derive every processed table above.

## Environment

Python 3.10+, scikit-learn, pandas, numpy, scipy, xgboost, lightgbm,
matplotlib, shap, lime, umap-learn, SALib, rdkit, pymatgen, matminer.
No commercial software was used.

## Data and Software Availability

All data and software used here are free, open, and already public;
nothing proprietary or confidential was used or is required to
reproduce any number, table, or figure in this repository.
