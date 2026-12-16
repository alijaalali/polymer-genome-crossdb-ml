import pandas as pd

df = pd.read_csv('tables/feature_group_ablation.csv')

PROP_NAMES = {
 'dielectric_total':'Dielectric constant',
 'refractive_index':'Refractive index',
 'bandgap_hse06':'Band gap (HSE06)',
 'atomization_energy':'Atomization energy',
}
MODEL_NAMES = {
 'RandomForest':'Random Forest','ExtraTrees':'Extra Trees','GradientBoosting':'Gradient Boosting',
 'HistGradientBoosting':'Hist Grad. Boosting','XGBoost':'XGBoost','LightGBM':'LightGBM',
 'KNN':'k-NN','KernelRidge_RBF':'Kernel Ridge (RBF)','SVR_RBF':'SVR (RBF)',
 'SVR_Linear':'SVR (Linear)','Ridge':'Ridge','Lasso':'Lasso','ElasticNet':'Elastic Net',
 'BayesianRidge':'Bayesian Ridge','MLP':'MLP','GaussianProcess':'Gaussian Process',
}

out = []
out.append(r"\begin{longtable}{p{2.6cm} p{2.6cm} p{2.2cm} p{2.2cm} p{1.6cm}}")
out.append(r"\caption{Complete feature-group ablation: in-distribution MAE with composition-only features versus composition plus two cheap structural descriptors (unit-cell volume per atom, number of distinct elements), all sixteen models, all four properties. A negative percent change means the structural descriptors helped. \label{tab:si_ablation}} \\")
out.append(r"\hline")
hdr = r"\textbf{Property} & \textbf{Model} & \textbf{Composition-only MAE} & \textbf{All-feature MAE} & \textbf{\% change} \\"
out.append(hdr)
out.append(r"\hline")
out.append(r"\endfirsthead")
out.append(r"\hline")
out.append(hdr)
out.append(r"\hline")
out.append(r"\endhead")

for prop in ['dielectric_total','refractive_index','bandgap_hse06','atomization_energy']:
    sub = df[df.property==prop].sort_values('composition_only')
    for _, row in sub.iterrows():
        pct = row['pct_change_MAE_adding_structural']
        sign = '+' if pct >= 0 else '-'
        out.append(f"{PROP_NAMES[prop]} & {MODEL_NAMES.get(row['model'],row['model'])} & {row['composition_only']:.4f} & {row['all']:.4f} & {sign}{abs(pct):.1f} \\\\")
    out.append(r"\hline")
out.append(r"\end{longtable}")
open('tables/si_ablation_full.tex','w').write("\n".join(out))
print("done,", len(df), "rows")
