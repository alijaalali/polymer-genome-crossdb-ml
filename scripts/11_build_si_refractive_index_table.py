import pandas as pd
import re

def escape_latex(s):
    s = str(s)
    s = s.replace('\\', r'\textbackslash{}')
    repl = {'&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#', '_': r'\_',
            '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}', '^': r'\textasciicircum{}'}
    for k, v in repl.items():
        s = s.replace(k, v)
    greek = {'α': r'$\alpha$', 'ω': r'$\omega$', 'β': r'$\beta$'}
    for k, v in greek.items():
        s = s.replace(k, v)
    return s

df = pd.read_csv('data/refractive_index_independent_dataset.csv')

out = []
out.append(r"\begin{longtable}{p{0.5cm} p{2.6cm} p{4.4cm} p{1.1cm} p{1.3cm} p{1.3cm} p{1.3cm} p{1.3cm}}")
out.append(r"\caption{Every record in the independent, real experimental refractive-index dataset used as the zero-shot transfer target for that property (264 polymers, real SMILES), with each polymer's best-matching Khazana structure's composition cosine similarity. \label{tab:si_refractive_index_full}} \\")
out.append(r"\hline")
hdr = r"\textbf{\#} & \textbf{Polymer name} & \textbf{Repeat-unit SMILES} & \textbf{$n$ (exp.)} & \textbf{Cosine sim.} & \textbf{Near-exact} & \textbf{Set} & \textbf{Reference} \\"
out.append(hdr)
out.append(r"\hline")
out.append(r"\endfirsthead")
out.append(r"\hline")
out.append(hdr)
out.append(r"\hline")
out.append(r"\endhead")

for _, row in df.iterrows():
    idx = int(row['idx'])
    name = escape_latex(row['polymer_name'])
    smiles = escape_latex(row['smiles_endcapped'])
    n_exp = row['exp_refractive_index']
    cos = row['khazana_composition_cosine_sim']
    near = 'Yes' if bool(row['khazana_near_exact_stoichiometry']) else '--'
    setname = row['set']
    out.append(
        f"{idx} & \\seqsplit{{{name}}} & \\texttt{{\\seqsplit{{{smiles}}}}} & {n_exp:g} & {cos:.3f} & {near} & {setname} & \\mainref{{13}} \\\\"
    )
out.append(r"\hline")
out.append(r"\end{longtable}")

open('tables/si_dataset_refractive_index_full_v2.tex', 'w').write('\n'.join(out))
print("wrote", len(df), "rows")
print('\n'.join(out[:14]))
