import json, glob, pandas as pd, numpy as np
R='/mnt/project-files/q1-hybrid-transformer/results/'; OUT='/mnt/project-files/q1-hybrid-transformer/manuscript/jbhi/supplement.tex'
MOD={'lonely':'Mental health','worry_sleep':'Mental health','suic_ideation':'Mental health (outcome)','suic_plan':'Mental health (excluded)','suic_attempt':'Mental health (excluded)','no_friends':'Social','truancy':'Social','peers_kind':'Social','par_homework':'Social','par_understand':'Social','par_know':'Social','par_privacy':'Social','attacked':'Violence','fight':'Violence','injured':'Violence','bullied':'Violence','hungry':'Hunger/hygiene','hand_before':'Hunger/hygiene','hand_toilet':'Hunger/hygiene','soap':'Hunger/hygiene','smoke_early':'Substance','smoke':'Substance','other_tobacco':'Substance','parent_tobacco':'Substance','alcohol_early':'Substance','alcohol':'Substance','drunk':'Substance','drug_early':'Substance','marijuana':'Substance','amphetamine':'Substance','ever_sex':'Sexual behaviour','sex_early':'Sexual behaviour','sitting':'Sedentary/BMI','underweight':'Sedentary/BMI','overweight':'Sedentary/BMI','obese':'Sedentary/BMI'}
esc=lambda x: str(x).replace('_','\\_').replace('%','\\%').replace('&','\\&')
d=pd.read_parquet('/home/claude/work/harmonised.parquet')
cov=d.groupby('survey')[list(MOD)].apply(lambda g: g.notna().mean()>0.5).T
L=[]; A=L.append
A(r"""\documentclass[journal,onecolumn]{IEEEtran}
\usepackage[T1]{fontenc}\usepackage{booktabs,longtable,graphicx,amsmath}\usepackage[hidelinks]{hyperref}
\begin{document}
\title{Supplementary Material for ``Cross-Country Transfer of Adolescent Suicidal Ideation Models from School Health Surveys''}
\maketitle
\renewcommand{\thetable}{S\arabic{table}}
""")
# S1 literature
A(r"\section*{Table S1. Studies reviewed for the research gap}")
A(r"\small\begin{longtable}{p{3.2cm}p{4.2cm}p{4.4cm}p{4.2cm}}\toprule Study & Data & Design & Relevance to this work\\\midrule")
lit=[("Kim et al., 2024 [3]","Korean youth survey; US and Norwegian cohorts","Gradient boosting; external validation in two countries","High-income countries only"),
("Donnelly et al., 2023/2025 [4]","GSHS, 34 LMICs, 82,494 students","Random forest; random 80:20 split, country as predictor","No country held out"),
("Shuvo, 2025 [5]","GSHS 2019--2021, five countries","Eleven classifiers; pooled 10-fold cross-validation","No country held out"),
("Mo et al., 2025 [10]","Student well-being datasets","GCN/GAT + Transformer hybrid","Random within-dataset splits"),
("Shi et al., 2025$^{a}$","Student well-being datasets","GCN with self-supervision","No cross-country evaluation"),
("Abio et al., 2022 [2]","GSHS, 53 LMICs","Multilevel regression","Epidemiology, not prediction"),
("Zhan et al., 2024 [12]","GSHS, 45 LMICs","Clustering of lifestyle risks","Epidemiology, not prediction"),
("Peltzer et al., 2016 [13]","GSHS Cambodia 2013","Logistic regression","Describes primary target"),
("Grinsztajn et al., 2022 [6]","45 tabular benchmarks","Trees vs deep networks","Trees strong on medium tabular data"),
("Gardner et al., 2023 [11]","TableShift, 15 tasks","In- vs out-of-distribution","Robustness methods rarely help"),
("Hollmann et al., 2025 [14]","Small tabular datasets","TabPFN foundation model","Not designed for $>$100k samples"),
("Li et al., 2024 [9]","Survey","GNNs for tabular data","Feature-graph methods"),
("Gorishniy et al., 2021 [7]; Ying et al., 2021 [15]; Lee et al., 2019 [8]","Benchmarks","FT-Transformer; Graphormer; Set Transformer","Building blocks of GIST")]
for r in lit: A(" & ".join(r)+r"\\")
A(r"\bottomrule\end{longtable}\normalsize")
A(r"\noindent $^{a}$X. Shi et al., \emph{Front. Psychol.}, vol. 16, art. 1682083, 2025 (not cited in the main text). Bracketed numbers refer to the main-text reference list.")
# S2 items
A(r"\section*{Table S2. Harmonised items and coverage by survey ($\bullet$ = fielded)}")
sv=list(cov.columns); short=[s.replace('_','\\,') for s in sv]
A(r"\scriptsize\setlength{\tabcolsep}{1.6pt}\begin{longtable}{ll"+"c"*len(sv)+r"}\toprule Item & Module & "+" & ".join(r"\rotatebox{90}{"+s+"}" for s in short)+r"\\\midrule")
for it in MOD:
    A(esc(it)+" & "+MOD[it]+" & "+" & ".join(r"$\bullet$" if cov.loc[it,s] else "" for s in sv)+r"\\")
A(r"\bottomrule\end{longtable}\normalsize")
# S3 hyperparameters and runtime
runs=pd.read_csv(R+'main_and_ablation_runs.csv')
t=runs.groupby('model').secs.median()
A(r"\section*{Table S3. Settings and median training time per run (CPU only)}")
A(r"\small\begin{longtable}{p{3cm}p{9cm}r}\toprule Model & Settings & Time (s)\\\midrule")
S={'GIST':r'$d$=32, 2 layers, 4 heads, dropout 0.1, item dropout 0.15, graph top-$k$=5, AdamW lr $2\times10^{-3}$, wd $10^{-4}$, batch 1,024, $\le$12 epochs, patience 3; 23,909 parameters',
'SetTransformer':r'As GIST without GCN, attention bias and item dropout; 21,793 parameters',
'GIST+adv':r'GIST + country classifier with gradient reversal ($\lambda$=0.1)','GIST-noGCN':r'GIST without GCN','GIST-noBias':r'GIST without attention bias','GIST-noDrop':r'GIST without item dropout',
'MLP':r'Two hidden layers of 128 units, dropout 0.2, mean imputation + missingness indicators','LogReg':r'L2, $C\in\{0.01,0.1,1\}$ chosen on validation countries; mean imputation + indicators',
'RandomForest':r'500 trees, min leaf 20; mean imputation + indicators','XGBoost':r'lr 0.03, depth 4, early stopping 50 rounds; native missing values','LightGBM':r'lr 0.03, 15 leaves, early stopping; native missing values'}
for m in ['GIST','GIST-noGCN','GIST-noBias','GIST-noDrop','GIST+adv','SetTransformer','MLP','LogReg','RandomForest','XGBoost','LightGBM']:
    A(f"{esc(m)} & {S[m]} & {t[m]:.0f}"+r"\\")
A(r"\bottomrule\end{longtable}\normalsize")
# S4 old config
A(r"\section*{Table S4. Abandoned initial configuration (width 64, 3 layers, up to 20 epochs), single runs}")
A(r"\small\begin{tabular}{llcccr}\toprule Target & Model (seed) & AUROC & AUPRC & ECE & Time (s)\\\midrule")
for f in sorted(glob.glob('/home/claude/work/old_config/run_*.json')):
    j=json.load(open(f)); parts=f.split('_'); tc,m,sd=parts[-3],parts[-2],parts[-1].replace('.json','')
    A(f"{tc} & {esc(m)} ({sd}) & {j['auroc']:.3f} & {j['auprc']:.3f} & {j['ece']:.3f} & {j['secs']:.0f}"+r"\\")
A(r"\bottomrule\end{tabular}\normalsize")
A(r"\par\noindent These runs were stopped because one run took 5--16 minutes on the CPU; the configuration was reduced before any further target-country result was examined. They are reported for completeness and were not used in any comparison.")
# S5 weighted
w=runs[runs.model.isin(['GIST','XGBoost','LightGBM','LogReg','SetTransformer','MLP','RandomForest'])].groupby(['test_country','model'])[['auroc','auroc_weighted']].mean()
A(r"\section*{Table S5. Unweighted and survey-weighted AUROC (mean of single-seed runs)}")
A(r"\small\begin{tabular}{llcc}\toprule Target & Model & AUROC & Weighted AUROC\\\midrule")
for (tc,m),r in w.iterrows(): A(f"{tc} & {esc(m)} & {r.auroc:.3f} & {r.auroc_weighted:.3f}"+r"\\")
A(r"\bottomrule\end{tabular}\normalsize")
# S6 label shift
ls=pd.read_csv(R+'label_shift_suic_ideation.csv').groupby(['test_country','model'])[['prev_true','prev_pred_mean','prev_em','ece_before','ece_after']].mean()
A(r"\section*{Table S6. Unsupervised prior-shift correction by expectation--maximisation (mean over seeds)}")
A(r"\small\begin{tabular}{llccccc}\toprule Target & Model & True prev. & Mean pred. & EM prior & ECE before & ECE after\\\midrule")
for (tc,m),r in ls.iterrows(): A(f"{tc} & {esc(m)} & {r.prev_true:.3f} & {r.prev_pred_mean:.3f} & {r.prev_em:.3f} & {r.ece_before:.3f} & {r.ece_after:.3f}"+r"\\")
A(r"\bottomrule\end{tabular}\normalsize")
# S7 subgroups
sg=pd.read_csv(R+'subgroups.csv'); sg['group']=sg.group.replace({'age<=14':'aged $\\le$13 y','age>=15':'aged $\\ge$14 y'})
A(r"\section*{Table S7. Subgroup discrimination (seed-averaged predictions)}")
A(r"\small\begin{longtable}{llrrcc}\toprule Target & Group & $n$ & Prevalence & Model & AUROC\\\midrule")
for _,r in sg.iterrows(): A(f"{r.tc} & {r.group} & {r.n} & {r.prev:.3f} & {esc(r.model)} & {r.auroc:.3f}"+r"\\")
A(r"\bottomrule\end{longtable}\normalsize")
A(r"\par\noindent Estimates for Viet Nam students aged $\le$13 years ($n$=23) are not interpretable.")
# S8 TRIPOD+AI
A(r"\section*{Table S8. TRIPOD+AI reporting summary}")
A(r"\small\begin{longtable}{p{5cm}p{10cm}}\toprule Topic & Where reported\\\midrule")
for a,b in [("Title, abstract","Title; Abstract (structured, 250 words)"),("Background, objectives","Section I"),("Data source, participants, dates","Section III-A, Table I"),("Outcome definition","Section III-A"),("Predictors and harmonisation","Section III-B, Table S2"),("Missing data handling","Sections III-B, IV-A, IV-B"),("Sample size","Table I; LOCO targets each have $>$3,000 students and $>$240 events"),("Model development and settings","Section IV-A, IV-B, Table S3"),("Evaluation and validation (LOCO)","Section IV-C"),("Performance measures, uncertainty","Section IV-C; Tables II--III; Figs. 2--4"),("Calibration, clinical utility","Fig. 4; Section V-A"),("Fairness, subgroups","Section V-A, Table S7"),("Robustness to missing modules","Section V-D, Fig. 3, Table IV, Table S9"),("Model updating","Section V-E (exploratory), Fig. S1"),("Temporal validation","Section V-F, Table V, Tables S11--S12"),("Limitations","Section VI-A"),("Ethics, data and code availability","End matter"),("Funding, conflicts","End matter [to be completed]"),("Use of generative AI","Acknowledgment")]:
    A(a+" & "+b+r"\\")
A(r"\bottomrule\end{longtable}\normalsize")
A(r"\par\noindent Section numbers refer to the main text; item-level checklist to be completed on the official TRIPOD+AI form at submission.")
# S9 masking across 16 countries
S9=pd.read_csv(R+'robustness16_trees_seed0.csv'); cc=['social','substance','violence','hygiene','social+substance','random50']
A(r"\section*{Table S9. Training with randomly masked items, all 16 LOCO targets (seed 0). Mean change in AUROC under each masking condition}")
A(r"\small\begin{tabular}{lccccccc}\toprule Model & Intact & Social & Substance & Violence & Hygiene & Soc.+subst. & Random 50\%\\\midrule")
for m in ['XGBoost','XGBoost+mask','LogReg','LogReg+mask']:
    g=S9[S9.model==m]; A(esc(m)+f" & {g.auroc_none.mean():.3f} & "+" & ".join(f"{(g['auroc_'+c]-g.auroc_none).mean():+.3f}" for c in cc)+r"\\")
A(r"\bottomrule\end{tabular}\normalsize")
A(r"\par\noindent Masked training appends two copies of the source data with each observed item set to missing with probability 0.15. Wilcoxon signed-rank tests across the 16 countries for masked versus standard XGBoost: intact AUROC $p=0.86$; masked conditions $p=0.07$--$0.70$.")
# S10 LOCO 5 seeds per country
L5=pd.read_csv(R+'loco16_auroc_5seeds.csv',index_col=0)[['GIST','SetTransformer','XGBoost','LightGBM','LogReg']]
A(r"\section*{Table S10. AUROC in each held-out country, predictions averaged over five seeds}")
A(r"\small\begin{tabular}{lccccc}\toprule Country & GIST & Set Transformer & XGBoost & LightGBM & Logistic reg.\\\midrule")
for c,r in L5.iterrows(): A(c+" & "+" & ".join(f"{v:.3f}" for v in r)+r"\\")
A(r"\midrule Mean & "+" & ".join(f"{v:.3f}" for v in L5.mean())+r"\\\bottomrule\end{tabular}\normalsize")
# S11 temporal validation, all designs
T=pd.read_csv(R+'temporal_summary.csv'); DN={'pooled':'Pooled','nohist':'No history','ownwave':'Own wave'}; TN={'BRN_2019':'Brunei 2019','PHL_2019':'Philippines 2019','THA_2021':'Thailand 2021'}
A(r"\section*{Table S11. Temporal validation: later-wave performance by training design (predictions averaged over three seeds)}")
A(r"\small\begin{longtable}{lllccccc}\toprule Target & Design & Model & AUROC (95\% CI) & ECE & Slope & Obs. prev. & Mean pred.\\\midrule")
for (t,d),g in T.groupby(['target','design'],sort=False):
    for _,r in g.iterrows(): A(f"{TN[t]} & {DN[d]} & {esc(r.model)} & {r.auroc:.3f} ({r.lo:.3f}--{r.hi:.3f}) & {r.ece:.3f} & {r.slope:.2f} & {r.obs_prev:.3f} & {r.mean_pred:.3f}"+r"\\")
A(r"\bottomrule\end{longtable}\normalsize")
A(r"\par\noindent Pooled: all surveys fielded up to 2016. No history: the same without the target country's earlier wave. Own wave: the earlier wave only. Prevalence and mean prediction are survey-weighted.")
# S12 drift and recalibration
D=pd.read_csv(R+'temporal_drift.csv'); RC=pd.read_csv(R+'temporal_recal.csv')
A(r"\section*{Table S12. Temporal drift (models trained without the target country) and intercept recalibration on $n$ later-wave students}")
A(r"\small\begin{tabular}{llcccc}\toprule Target & Model & AUROC earlier & AUROC later & ECE earlier & ECE later\\\midrule")
for (t,m),g in D.groupby(['target','model'],sort=False):
    e=g.iloc[0]; l=g.iloc[1]; A(f"{TN[t]} & {esc(m)} & {e.auroc:.3f} ({e.lo:.3f}--{e.hi:.3f}) & {l.auroc:.3f} ({l.lo:.3f}--{l.hi:.3f}) & {e.ece:.3f} & {l.ece:.3f}"+r"\\")
A(r"\bottomrule\end{tabular}\par\vspace{1em}")
A(r"\begin{longtable}{llcccc}\toprule Target & Model & ECE before & ECE, $n$=100 & ECE, $n$=200 & ECE, $n$=500\\\midrule")
for (t,m),g in RC.groupby(['target','model'],sort=False):
    g=g.set_index('n'); A(f"{TN[t]} & {esc(m)} & {g.loc[200,'ece_raw']:.3f} & "+" & ".join(f"{g.loc[n,'ece_icpt']:.3f}" for n in [100,200,500])+r"\\")
A(r"\bottomrule\end{longtable}\normalsize")
A(r"\par\noindent Recalibration re-estimates the intercept of the pooled model on $n$ random later-wave students; medians over 200 draws, ECE computed on the remaining students.")
A(r"\section*{Figure S1. Value of labelled students from the target country}")
A(r"\begin{center}\includegraphics[width=0.9\textwidth]{fig4_local_labels.pdf}\end{center}")
A(r"\par\noindent Left: AUROC of transferred models against a logistic regression trained only on $k$ local students (shaded: 2.5th--97.5th percentile over 100 draws). Right: expected calibration error after intercept recalibration on $k$ local students; thin horizontal lines show the ECE before recalibration.")
A(r"\end{document}")
open(OUT,'w').write("\n".join(L)); print('ok')
