import pandas as pd

ood_df = pd.read_csv('data/results_ood_zeroshot_metrics.csv')
ood_boot = pd.read_csv('data/results_ood_bootstrap.csv')

PROP_NAMES = {
 'dielectric_total':'Dielectric constant',
 'refractive_index':'Refractive index',
 'bandgap_hse06':'Band gap (HSE06)',
}
MODEL_NAMES = {
 'RandomForest':'Random Forest','ExtraTrees':'Extra Trees','GradientBoosting':'Gradient Boosting',
 'HistGradientBoosting':'Hist Grad. Boosting','XGBoost':'XGBoost','LightGBM':'LightGBM',
 'KNN':'k-NN','KernelRidge_RBF':'Kernel Ridge (RBF)','SVR_RBF':'SVR (RBF)',
 'SVR_Linear':'SVR (Linear)','Ridge':'Ridge','Lasso':'Lasso','ElasticNet':'Elastic Net',
 'BayesianRidge':'Bayesian Ridge','MLP':'MLP','GaussianProcess':'Gaussian Process',
}
TIER_NAMES = {'all_element_set_match':'Element-set','near_exact_stoichiometry':'Near-exact'}
SRC_NAMES = {'ACS_Mater_Au_2024':'ACS Mater. Au 2024','Molecules_2020':'Molecules 2020','OpenPoly':'OpenPoly'}

out = []
out.append(r"{\footnotesize")
out.append(r"\begin{longtable}{p{2.1cm} p{1.5cm} p{2.3cm} p{0.9cm} p{1.0cm} p{2.3cm}}")
out.append(r"\caption{Full zero-shot external-transfer benchmark, all sixteen model families, composition-only features, both composition-overlap tiers against Khazana (property, external-set pairing given in Table~1 of the main text). 95\% CI from a 200-resample cluster bootstrap. \label{tab:si_full_ood}} \\")
out.append(r"\hline")
hdr = r"\textbf{Property} & \textbf{Tier} & \textbf{Model} & \textbf{MAE} & \textbf{$R^2$} & \textbf{95\% CI ($R^2$)} \\"
out.append(hdr)
out.append(r"\hline")
out.append(r"\endfirsthead")
out.append(r"\hline")
out.append(hdr)
out.append(r"\hline")
out.append(r"\endhead")

for prop, src in [('dielectric_total','ACS_Mater_Au_2024'),('refractive_index','Molecules_2020'),('bandgap_hse06','OpenPoly')]:
    for tier in ['all_element_set_match','near_exact_stoichiometry']:
        s = ood_df[(ood_df.property==prop)&(ood_df.external_source==src)&(ood_df.overlap_tier==tier)].sort_values('MAE')
        for _, row in s.iterrows():
            b = ood_boot[(ood_boot.property==prop)&(ood_boot.model==row['model'])&(ood_boot.external_source==src)&(ood_boot.overlap_tier==tier)]
            if len(b):
                lo, hi = b.iloc[0]['R2_boot_lo'], b.iloc[0]['R2_boot_hi']
                ci = f"[{lo:.2f}, {hi:.2f}]"
            else:
                ci = "--"
            out.append(f"{PROP_NAMES[prop]} & {TIER_NAMES[tier]} & {MODEL_NAMES.get(row['model'],row['model'])} & {row['MAE']:.3f} & {row['R2']:.2f} & {ci} \\\\")
        out.append(r"\hline")
out.append(r"\end{longtable}")
out.append(r"}")
open('tables/si_full_ood_benchmark_v2.tex','w').write("\n".join(out))
print("done")
print("\n".join(out[:14]))
