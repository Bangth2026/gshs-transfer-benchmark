"""Supplementary Material for the v5 (revised) manuscript.  Reads result CSVs; writes supplement.tex."""
import json, glob, os, numpy as np, pandas as pd
R = '/mnt/project-files/q1-hybrid-transformer/results/'; RV = '/home/claude/work/results_rev/'
OUT = '/mnt/project-files/q1-hybrid-transformer/manuscript/jbhi_v6/supplement.tex'
MOD = {'lonely': 'Mental health', 'worry_sleep': 'Mental health', 'suic_ideation': 'Outcome', 'suic_plan': 'Excluded', 'suic_attempt': 'Excluded',
       'no_friends': 'Social', 'truancy': 'Social', 'peers_kind': 'Social', 'par_homework': 'Social', 'par_understand': 'Social', 'par_know': 'Social', 'par_privacy': 'Social',
       'attacked': 'Violence', 'fight': 'Violence', 'injured': 'Violence', 'bullied': 'Violence', 'hungry': 'Hunger/hygiene', 'hand_before': 'Hunger/hygiene',
       'hand_toilet': 'Hunger/hygiene', 'soap': 'Hunger/hygiene', 'smoke_early': 'Substance$^\\dagger$', 'smoke': 'Substance', 'other_tobacco': 'Substance',
       'parent_tobacco': 'Substance', 'alcohol_early': 'Substance$^\\dagger$', 'alcohol': 'Substance', 'drunk': 'Substance', 'drug_early': 'Substance$^\\dagger$',
       'marijuana': 'Substance', 'amphetamine': 'Substance', 'ever_sex': 'Sexual behaviour', 'sex_early': 'Sexual behaviour$^\\dagger$', 'sitting': 'Sedentary/BMI',
       'underweight': 'Sedentary/BMI', 'overweight': 'Sedentary/BMI', 'obese': 'Sedentary/BMI'}
INPUTS = [k for k, v in MOD.items() if v not in ('Outcome', 'Excluded')]
NAMES = {'BGD': 'Bangladesh', 'BRN': 'Brunei', 'BTN': 'Bhutan', 'IDN': 'Indonesia', 'KHM': 'Cambodia', 'LAO': 'Lao PDR', 'LKA': 'Sri Lanka', 'MDV': 'Maldives',
         'MMR': 'Myanmar', 'MNG': 'Mongolia', 'MYS': 'Malaysia', 'NPL': 'Nepal', 'PHL': 'Philippines', 'THA': 'Thailand', 'TLS': 'Timor-Leste', 'VNM': 'Viet Nam'}
MN = {'LogReg': 'Logistic reg.', 'RandomForest': 'Random forest', 'SetTransformer': 'Set Transformer'}
esc = lambda x: str(x).replace('_', '\\_').replace('%', '\\%').replace('&', '\\&')
mn = lambda m: esc(MN.get(m, m))
d = pd.read_parquet('/home/claude/work/harmonised.parquet')
cov = d.groupby('survey')[list(MOD)].apply(lambda g: g.notna().any()).T
nonmiss = d.groupby('survey')[list(MOD)].apply(lambda g: g.notna().mean()).T
L = []; A = L.append
A(r"""\documentclass[journal,onecolumn]{IEEEtran}
\usepackage[T1]{fontenc}\usepackage{booktabs,longtable,graphicx,amsmath,amssymb,xcolor}\usepackage[hidelinks]{hyperref}\graphicspath{{../figures/}}
\begin{document}
\title{Supplementary Material for ``Transfer of Adolescent Suicidal Ideation Models Across Countries and Survey Waves: An Equivalence Benchmark on School Health Surveys from 16 Asian Countries''}
\maketitle
\renewcommand{\thetable}{S\arabic{table}}
\noindent All values are computed from the analysis outputs in the code repository. Section, table and figure numbers without the prefix S refer to the main text. Analyses marked \emph{post hoc} were added after the main results were known.
""")
# ---------------- S1
A(r"\section*{Table S1. Literature search and studies informing the research gap}")
A(r"\noindent\textit{Search (14 December 2026).} PubMed (web interface) and OpenAlex (API), publication years 2015--2026. IEEE Xplore (command search, all metadata) was searched on the same day with the P1 string without field tags: 12 records, none duplicated and none eligible. Scopus was not searched because it requires an institutional sign-in; OpenAlex covers most Scopus-indexed journals.\par")
A(r"\noindent P1 (PubMed): (adolescen*[tiab] OR student*[tiab] OR youth[tiab] OR teen*[tiab]) AND suicid*[tiab] AND (``machine learning''[tiab] OR ``deep learning''[tiab] OR ``artificial intelligence''[tiab] OR ``gradient boosting''[tiab] OR ``random forest''[tiab] OR XGBoost[tiab] OR ``neural network*''[tiab] OR transformer*[tiab]) AND (``external validation''[tiab] OR ``externally validated''[tiab] OR ``external test*''[tiab] OR ``cross-national''[tiab] OR ``cross-country''[tiab] OR transportab*[tiab] OR generaliz*[tiab] OR generalis*[tiab] OR ``Global School-based Student Health Survey''[tiab] OR GSHS[tiab]) AND 2015:2026[dp]: 50 records.\par")
A(r"\noindent P2 (PubMed): suicid*[tiab] AND (GSHS[tiab] OR ``Global School-based Student Health Survey''[tiab]) AND (predict*[tiab] OR ``machine learning''[tiab] OR classif*[tiab] OR XGBoost[tiab] OR ``random forest''[tiab] OR ``neural network*''[tiab]) AND 2015:2026[dp]: 34 records.\par")
A(r"\noindent O1 (OpenAlex, title and abstract, articles and preprints): (suicide OR suicidal) AND (adolescent OR adolescents OR student OR students OR youth) AND (``machine learning'' OR ``deep learning'' OR ``gradient boosting'' OR ``random forest'' OR XGBoost OR ``neural network'' OR transformer) AND (``external validation'' OR ``externally validated'' OR ``cross-national'' OR ``cross-country'' OR transportability OR generalizability OR GSHS OR ``Global School-based Student Health Survey''): 66 records.\par\vspace{0.4em}")
A(r"\noindent\textit{Eligibility.} A prediction or classification model of suicidal ideation, plan or attempt (alone or in a composite), in adolescents from a general or school population, evaluated in a population other than the one used for development (another country, region, survey or held-out jurisdiction). Screening of titles and abstracts was done by one reviewer; full texts of included records were checked for the populations used. This is a structured search with single screening, not a systematic review.\par\vspace{0.4em}")
A(r"\small\begin{tabular}{lr}\toprule Flow & Records\\\midrule Identified (P1 50, P2 34, O1 66, IEEE Xplore 12) & 162\\ Duplicates removed & 38\\ Screened & 124\\ \quad Excluded: epidemiological or association study, no prediction model & 33\\ \quad Excluded: other outcome or population (non-suicidal self-injury, depression, anxiety, adults) & 23\\ \quad Excluded: clinical or inpatient population & 12\\ \quad Excluded: speech, text, social media, imaging, wearable or electronic records & 15\\ \quad Excluded: review, meta-analysis or commentary (used as background) & 11\\ \quad Excluded: not a research article, retracted or unrelated & 12\\ \quad Excluded: survey-based, validated only within the development sample & 9\\ Included & 9\\ \quad of which: across countries & 3\\ \quad of which: within one country (another region, survey or jurisdiction) & 6\\ \bottomrule\end{tabular}\normalsize\par\vspace{0.4em}")
A(r"\noindent Included across countries: Kim et al.\ 2024 (Korea to US and Norway); Tate et al.\ 2022 (twin cohorts, Sweden and the Netherlands; genetic and questionnaire predictors); Liu H. et al.\ 2026 (GSHS Argentina to Anguilla and Jamaica). Within one country: Li Q.\ et al.\ 2024 (China); Yan J.\ et al.\ 2023 (China); Lee H.\ et al.\ 2024 (Korea, KYRBS to KNHANES); Nanning multicentre study 2026 (China, doi 10.1186/s12888-026-08958-2); Liu J.\ et al.\ 2026, preprint (China, Chongqing to Shaanxi and Yunnan); Buaka 2026, preprint (US YRBS, held-out jurisdictions). Among GSHS machine-learning studies without a held-out country, Shuvo 2025 was retrieved (O1) and Donnelly et al.\ 2025 was identified from other sources. A record-level screening log is included in the code archive.\par\vspace{0.6em}")
A(r"\small\begin{longtable}{p{3.3cm}p{4.0cm}p{4.6cm}p{4.0cm}}\toprule Study & Data & Design & Relevance to this work\\\midrule")
lit = [("Liu L. et al., J. Med. Internet Res., 2025", "Systematic review, 42 prediction studies of adolescent suicide", "Pooled discrimination; search to April 2024", "Only 5 of 42 studies reported external validation"),
       ("Kim H. et al., J. Med. Internet Res., 2024", "Korean youth survey; two external high-income cohorts", "Gradient boosting; derivation and external validation", "Cross-country validation, single source country, high-income targets"),
       ("Liu H. et al., Front. Psychiatry, 2026", "GSHS Argentina 2018 (training); Anguilla 2016, Jamaica 2017 (validation)", "XGBoost; suicide attempts; external AUROC 0.79", "Cross-country GSHS transfer from one source country; Americas"),
       ("Donnelly H. K. et al., Suicide Life Threat. Behav., 2025", "GSHS, 34 LMICs, 82,494 students", "Random forest; random split; country as predictor", "No country held out"),
       ("Shuvo T. A., Inform. Health, 2025", "GSHS, five countries", "Eleven classifiers; pooled cross-validation", "No country held out"),
       ("Lin G.-M. et al., IEEE J. Biomed. Health Inform., 2020", "Military personnel, Taiwan", "Six classifiers on stress-questionnaire domains", "Single population"),
       ("Buaka S., Preprints.org, 2026 (preprint)", "US YRBS 2015--2023, 250 site-year surveys", "Not-asked versus not-answered indicators; held-out clusters and jurisdictions", "Missingness provenance within one country; discrimination, not cross-country calibration"),
       ("Tate A. E. et al., Transl. Psychiatry, 2022", "Swedish and Dutch twin cohorts", "Stacked ensemble; transfer between cohorts", "Cross-country, high-income, genetic predictors"),
       ("Mo L. et al., PLoS One, 2025", "Student well-being datasets", "Multi-topology graph networks", "Random within-dataset splits"),
       ("Abio A. et al., Soc. Psychiatry Psychiatr. Epidemiol., 2022", "GSHS, 53 LMICs", "Multilevel regression", "Epidemiology; predictor selection"),
       ("Zhan Y. et al., BMC Glob. Public Health, 2024", "GSHS, 45 LMICs", "Clustering of lifestyle risks", "Epidemiology; predictor selection")]
for r in lit: A(" & ".join(r) + r"\\")
A(r"\bottomrule\end{longtable}\normalsize")
A(r"\noindent Donnelly et al.\ was published online in December 2023 and in print in volume 55 (2025); we cite the print year.")
# ---------------- S2
A(r"\section*{Table S2. Harmonised items and coverage by survey}")
sv = list(cov.columns); short = [s.replace('_', '\\,') for s in sv]
A(r"\scriptsize\setlength{\tabcolsep}{1.5pt}\begin{longtable}{ll" + "c" * len(sv) + r"}\toprule Item & Module & " + " & ".join(r"\rotatebox{90}{" + s + "}" for s in short) + r"\\\midrule")
for it in MOD:
    cells = []
    for s in sv:
        if not cov.loc[it, s]: cells.append("")
        elif nonmiss.loc[it, s] < 0.5: cells.append(r"$\circ$")
        else: cells.append(r"$\bullet$")
    A(esc(it) + " & " + MOD[it] + " & " + " & ".join(cells) + r"\\")
A(r"\midrule Predictor items fielded (of 33) & & " + " & ".join(str(int(cov.loc[INPUTS, s].sum())) for s in sv) + r"\\")
A(r"\bottomrule\end{longtable}\normalsize")
A(r"\noindent $\bullet$ fielded, answered by $\ge$50\% of students; $\circ$ fielded, answered by $<$50\% (mostly skip-pattern items); blank: not fielded. $^\dagger$Skip-pattern item asked only of students who reported the behaviour (age at first cigarette, drink, drug use or sexual intercourse before 14 years), so most values are missing by design in every survey. An item counts as fielded if any student answered it; this is the convention of Table I. Excluded from the harmonised set because definitions differ between the pre-2014 and post-2014 conventions: fruit, vegetable and soft-drink intake, tooth brushing, physical activity and the redefined 2019+ bullying items.")
# ---------------- S3
runs = pd.read_csv(R + 'main_and_ablation_runs.csv'); t = runs.groupby('model').secs.median()
A(r"\section*{Table S3. Settings, tuning and median training time per run (CPU only)}")
A(r"\small\begin{longtable}{p{3cm}p{9.5cm}r}\toprule Model & Settings & Time (s)\\\midrule")
S = {'GIST': r'$d$=32, 2 layers, 4 heads, dropout 0.1, item dropout 0.15, graph top-$k$=5, AdamW lr $2\times10^{-3}$, wd $10^{-4}$, batch 1,024, $\le$12 epochs, patience 3; 23,909 parameters',
     'SetTransformer': r'As GIST without GCN, attention bias and item dropout; 21,793 parameters',
     'GIST+adv': r'GIST + country classifier with gradient reversal ($\lambda$=0.1)', 'GIST-noGCN': r'GIST without GCN', 'GIST-noBias': r'GIST without attention bias', 'GIST-noDrop': r'GIST without item dropout',
     'MLP': r'Two hidden layers of 128 units, dropout 0.2, mean imputation + missingness indicators', 'LogReg': r'L2, $C\in\{0.01,0.1,1\}$ chosen on validation log loss; mean imputation + indicators',
     'RandomForest': r'500 trees, min leaf 20; mean imputation + indicators', 'XGBoost': r'lr 0.03, depth 4, subsample 0.8, early stopping 50 rounds; native missing values', 'LightGBM': r'lr 0.03, 15 leaves, early stopping; native missing values'}
for m in ['GIST', 'GIST-noGCN', 'GIST-noBias', 'GIST-noDrop', 'GIST+adv', 'SetTransformer', 'MLP', 'LogReg', 'RandomForest', 'XGBoost', 'LightGBM']:
    A(f"{mn(m)} & {S[m]} & {t[m]:.0f}" + r"\\")
DR = pd.read_csv(RV + 'deep_runs.csv') if os.path.exists(RV + 'deep_runs.csv') else pd.DataFrame()
ft = DR[DR.model == 'FT-Transformer'] if len(DR) else DR
if len(ft): A(r"FT-Transformer (post hoc) & Every item a token; missing value has its own embedding; no graph, no item dropout; GIST training settings & " + f"{ft.secs.median():.0f}" + r"\\")
A(r"\bottomrule\end{longtable}\normalsize")
gr = DR[DR.model.str.startswith('GIST_d')] if len(DR) else DR
_gj = glob.glob(RV + 'deep/*GIST_d*.json')
if _gj:
    gr = pd.DataFrame([json.load(open(f)) for f in _gj])
    gr['mean_pred'] = [float(np.load(RV + f"deep/pred_{r.target}_{r.model}_s{int(r.seed)}.npy").mean()) for r in gr.itertuples()]
if len(gr):
    A(r"\par\noindent\textit{GIST tuning grid (post hoc; seeds 0--2; a narrow grid over width and depth, learning rate fixed at 0.002).} Configurations were ranked on validation log loss in the two validation countries within each seed; the target AUROC is shown for transparency and was not used for selection. Values are means over three seeds; Chosen: number of seeds in which the configuration had the lowest validation log loss.\par")
    GS = pd.read_csv(RV + 'grid_selection.csv') if os.path.exists(RV + 'grid_selection.csv') else None
    A(r"\small\begin{tabular}{llccccc}\toprule Target & Configuration & Val. log loss & Target AUROC & Target ECE & Mean pred. & Chosen\\\midrule")
    gm = gr.groupby(['target', 'model']).agg(val_logloss=('val_logloss', 'mean'), auroc=('auroc', 'mean'), ece=('ece', 'mean'), n=('seed', 'nunique')).reset_index()
    mpc = 'mean_pred' if 'mean_pred' in gr.columns else None
    for _, r in gm.sort_values(['target', 'val_logloss']).iterrows():
        ch = int(((GS.target == r.target) & (GS.selected == r.model)).sum()) if GS is not None else 0
        mp = f"{gr[(gr.target == r.target) & (gr.model == r.model)][mpc].mean():.3f}" if mpc else "--"
        A(f"{NAMES[r.target]} & {esc(r.model.replace('GIST_', ''))} & {r.val_logloss:.4f} & {r.auroc:.3f} & {r.ece:.3f} & {mp} & {ch}/{r.n}" + r"\\")
    A(r"\bottomrule\end{tabular}\normalsize")
    if GS is not None:
        A(r"\par\noindent Selected versus default (d32\_L2) configuration, mean over seeds. ``Selected'' is the configuration with the lowest validation log loss in each seed, so it can differ between seeds; when one configuration wins in every seed, the selected values equal that configuration's row above: " + "; ".join(f"{NAMES[t]} AUROC {g.auroc_sel.mean():.3f} vs {g.auroc_def.mean():.3f}, ECE {g.ece_sel.mean():.3f} vs {g.ece_def.mean():.3f}, mean prediction {g.mp_sel.mean():.3f} vs {g.mp_def.mean():.3f}" for t, g in GS.groupby('target')) + ".\\par")
BC = RV + 'bias_check.json'
if os.path.exists(BC):
    A(r"\par\noindent\textit{Attention-bias check (post hoc; full GIST, seed 0).} A unit test confirmed that the structural bias shifts each attention logit by exactly $\beta_h\tilde A_{ij}$ (maximum error $10^{-7}$).\par\small\begin{tabular}{lcccccc}\toprule Target & $\beta_h$ (4 heads) & Mean / max $\tilde A_{ij}$ ($i\neq j$) & Median $|$content logit$|$ & Mean / max $|\Delta p|$ with $\beta=0$ & AUROC & AUROC, $\beta=0$\\\midrule")
    for r in json.load(open(BC)):
        A(f"{NAMES[r['target']]} & {', '.join(f'{b:.2f}' for b in r['beta'])} & {r['A_offdiag_mean']:.3f} / {r['A_offdiag_max']:.3f} & {r['median_abs_attention_logit']:.3f} & {r['mean_abs_pred_change']:.4f} / {r['max_abs_pred_change']:.4f} & {r['auroc_with']:.4f} & {r['auroc_beta0']:.4f}" + r"\\")
    A(r"\bottomrule\end{tabular}\normalsize\par\noindent The scales stayed near their initial value of 1: the bias is applied but the model makes almost no use of it.\par")
# ---------------- S4
A(r"\section*{Table S4. Abandoned initial configuration (width 64, 3 layers, up to 20 epochs), single runs}")
A(r"\small\begin{tabular}{llcccr}\toprule Target & Model (seed) & AUROC & AUPRC & ECE & Time (s)\\\midrule")
for f in sorted(glob.glob('/home/claude/work/old_config/run_*.json')):
    j = json.load(open(f)); parts = f.split('_'); tc, m, sd = parts[-3], parts[-2], parts[-1].replace('.json', '')
    A(f"{tc} & {mn(m)} ({sd}) & {j['auroc']:.3f} & {j['auprc']:.3f} & {j['ece']:.3f} & {j['secs']:.0f}" + r"\\")
A(r"\bottomrule\end{tabular}\normalsize")
A(r"\par\noindent Stopped because one run took 5--16 minutes on the CPU; reported for completeness and not used in any comparison.")
# ---------------- S5
w = runs[runs.model.isin(['GIST', 'XGBoost', 'LightGBM', 'LogReg', 'SetTransformer', 'MLP', 'RandomForest'])].groupby(['test_country', 'model'])[['auroc', 'auroc_weighted']].mean()
A(r"\section*{Table S5. Unweighted and survey-weighted AUROC in the primary targets (mean of single-seed runs)}")
A(r"\small\begin{tabular}{llcc}\toprule Target & Model & AUROC & Weighted AUROC\\\midrule")
for (tc, m), r in w.iterrows(): A(f"{NAMES[tc]} & {mn(m)} & {r.auroc:.3f} & {r.auroc_weighted:.3f}" + r"\\")
A(r"\bottomrule\end{tabular}\normalsize")
A(r"\par\noindent Single-seed means differ slightly from Table II, which uses predictions averaged over seeds.")
# ---------------- S6
ls = pd.read_csv(RV + 'label_shift_v2.csv')
A(r"\section*{Table S6. Unsupervised label-shift correction (post hoc, revised implementation)}")
A(r"\small\begin{longtable}{lllcccccccc}\toprule Target & Seed & Model & Setting & True & $\pi_s$ & EM prior & BBSE prior & ECE raw & ECE BCTS & ECE EM / BBSE\\\midrule")
for _, r in ls.iterrows():
    st = {'target country': 'target', 'simulated source shift to 0.05': 'sim. 0.05', 'simulated source shift to 0.25': 'sim. 0.25'}[r.setting]
    e = (f"{r.ece_raw:.3f} & {r.ece_bcts:.3f} & {r.ece_em:.3f} / {r.ece_bbse:.3f}") if pd.notna(r.ece_raw) else "-- & -- & --"
    A(f"{NAMES[r.target]} & {r.seed} & {mn(r.model)} & {st} & {r.true_prev:.3f} & {r.pi_source:.3f} & {r.em_prior:.3f} & {r.bbse_prior:.3f} & {e}" + r"\\")
A(r"\bottomrule\end{longtable}\normalsize")
A(r"\par\noindent Half of the validation-country students were used to fit bias-corrected calibration (BCTS: logistic recalibration of the logit) and the BBSE confusion matrix; the other half was resampled to a known prevalence (0.05 or 0.25) to check the estimators (``sim.''). $\pi_s$: source prior after BCTS. On simulated shift both estimators recovered the prior; in the target countries the prior was driven to a boundary in 10 of 12 runs, which indicates that the label-shift assumption (only the outcome rate differs) is violated between countries.")
# ---------------- S7
sg = pd.read_csv(R + 'subgroups.csv'); sg['group'] = sg.group.replace({'age<=14': 'aged $\\le$13 y', 'age>=15': 'aged $\\ge$14 y'})
A(r"\section*{Table S7. Subgroup discrimination (seed-averaged predictions)}")
A(r"\small\begin{longtable}{llrrcc}\toprule Target & Group & $n$ & Prevalence & Model & AUROC\\\midrule")
for _, r in sg.iterrows(): A(f"{NAMES.get(r.tc, r.tc)} & {r.group} & {r.n} & {r.prev:.3f} & {mn(r.model)} & {r.auroc:.3f}" + r"\\")
A(r"\bottomrule\end{longtable}\normalsize")
A(r"\par\noindent Estimates for Viet Nam students aged $\le$13 years ($n$=23) are not interpretable.")
# ---------------- S8 TRIPOD+AI full
A(r"\section*{Table S8. TRIPOD+AI checklist}")
A(r"\small\begin{longtable}{p{1.1cm}p{5.6cm}p{8.6cm}}\toprule Item & Topic & Where reported / response\\\midrule")
TR = [("1", "Title", "Title"), ("2", "Abstract", "Abstract (structured, $\\le$250 words)"),
      ("3a", "Healthcare context and rationale", "Sec.~I, paragraphs 1--2"), ("3b", "Target population, intended purpose and users", "Sec.~I, paragraph 4 (intended use); Sec.~VI"),
      ("3c", "Known health inequalities", "Sec.~I (LMIC burden; Khmer minority); Sec.~VI-A (out-of-school youth, ethnicity unrecorded)"),
      ("4", "Objectives", "Sec.~I; contributions list"), ("5a", "Data sources", "Sec.~III-A; Table I"), ("5b", "Dates of data collection", "Table I (survey years); download December 2026"),
      ("6a", "Setting", "Sec.~III-A (school-based, two-stage cluster sample)"), ("6b", "Eligibility", "Sec.~III-A (all public Asian GSHS files from 2012)"),
      ("6c", "Treatments received", "Not applicable (population survey)"), ("7", "Data preparation and quality checks", "Sec.~III-B; unit tests; Table S2"),
      ("8a", "Outcome definition", "Sec.~III-A"), ("8b", "Outcome assessment requiring interpretation", "Not applicable (self-report)"), ("8c", "Blinding of outcome assessment", "Not applicable (anonymous self-report questionnaire)"),
      ("9a", "Choice of predictors", "Sec.~III-B"), ("9b", "Predictor definitions", "Table S2; code repository"), ("9c", "Blinding of predictor assessment", "Not applicable (same questionnaire)"),
      ("10", "Sample size", "Table I; each primary target has $>$3,200 students and $>$240 events, above the 100--200 events usually recommended for external validation"),
      ("11", "Missing data", "Sec.~IV-B; median item nonresponse in Sec.~III-B; Table S14"),
      ("12a", "How data were used (development, evaluation)", "Sec.~IV-C (LOCO; validation countries)"), ("12b", "Predictor handling", "Sec.~IV-A, IV-B"),
      ("12c", "Model type, building, hyperparameter tuning", "Sec.~IV-A; Table S3"), ("12d", "Heterogeneity across clusters/countries", "Sec.~IV-C (random-effects meta-analysis, prediction interval)"),
      ("12e", "Performance measures", "Sec.~IV-C"), ("12f", "Model updating", "Sec.~IV-D (intercept recalibration)"), ("12g", "Comparison with other models", "Sec.~IV-A comparators"),
      ("13", "Class imbalance", "Sec.~IV-B (not corrected; probabilities kept on natural scale)"), ("14", "Fairness", "Table S7 (sex, age); Sec.~VI-A"),
      ("15", "Model output", "Predicted probability; thresholds in Table S13"), ("16", "Differences between development and evaluation data", "Table I; Table S2; Sec.~V-D"),
      ("17", "Ethics", "Data, Code and Ethics section; exempted by the SIU ethics committee, decision no. 196210, 12 December 2026"), ("18a", "Funding", "First-page footnote: no specific funding"), ("18b", "Conflicts of interest", "Acknowledgment: the author declares no competing interests"),
      ("18c", "Protocol", "No protocol was published; primary targets and LOCO design were fixed before analysis, and later analyses are labelled post hoc"),
      ("18d", "Registration", "Not registered"), ("18e", "Data availability", "Data, Code and Ethics section (WHO repository; redistribution not permitted)"),
      ("18f", "Code availability", "Data, Code and Ethics section (code, seeds, library versions and aggregate results; GitHub Bangth2026/gshs-transfer-benchmark, Zenodo doi:10.5281/zenodo.25179618)"), ("19", "Patient and public involvement", "None; this secondary analysis involved no students, teachers or community members"),
      ("20a", "Participant flow", "Sec.~III-A (118,743 students, 2,272 without outcome)"), ("20b", "Participant characteristics", "Table I; Table S7"),
      ("20c", "Comparison of development and evaluation data", "Table I; Table S2"), ("21", "Number of participants and outcome events", "Table I; Table II"),
      ("22", "Full model / access", "Code repository (model weights for the pooled models)"), ("23a", "Performance estimates with CIs", "Tables II--V; Fig.~2; Tables S10--S13"),
      ("23b", "Heterogeneity across clusters", "Fig.~1; $I^2$ and prediction interval in Sec.~V-B"), ("24", "Model updating results", "Sec.~V-F; Table V; Fig.~S1"),
      ("25", "Interpretation", "Sec.~VI"), ("26", "Limitations", "Sec.~VI-A"), ("27a", "Handling of poor-quality or unavailable input", "Sec.~V-D, VI (unasked items; recommendation to code them separately)"),
      ("27b", "User interaction and expertise", "Sec.~I, VI (population planning, not individual labelling)"), ("27c", "Future research", "Sec.~VI, VII")]
for a, b, c in TR: A(f"{a} & {b} & {c}" + r"\\")
A(r"\bottomrule\end{longtable}\normalsize")
# ---------------- S9 masking
MC = pd.read_csv(RV + 'masked_item_counts.csv')
A(r"\section*{Table S9. Items removed under each masking condition, and masking results in every held-out country}")
A(r"\small\begin{tabular}{lcccccccc}\toprule Country & Fielded & Social & Substance & Violence & Hygiene & Soc.+subst. & Random 50\% & Nonresponse (\%)\\\midrule")
for _, r in MC.iterrows():
    A(f"{NAMES[r.country]} & {r.fielded} & {r.social} & {r.substance} & {r.violence} & {r.hygiene} & {r['social+substance']} & {r.random50} & {r.nonresp_median_pct:.1f}" + r"\\")
A(r"\bottomrule\end{tabular}\normalsize")
A(r"\par\noindent Fielded: predictor items asked in at least one of the country's waves (Brunei, the Philippines and Thailand pool two waves, e.g.\ Philippines 31 items in 2015 and 25 in 2019). Other columns: number of items actually removed in the target country (an item already not fielded cannot be removed). Nonresponse: median item nonresponse among fielded items.\par\vspace{0.6em}")
RR = pd.read_csv(RV + 'rob16v2_runs.csv') if os.path.exists(RV + 'rob16v2_runs.csv') else None
if RR is not None:
    cc = ['social', 'substance', 'violence', 'hygiene', 'social+substance', 'random50', 'worry_sleep', 'lonely', 'lonely+worry_sleep']
    hd = ['Soc.', 'Subst.', 'Viol.', 'Hyg.', 'S+S', 'R50', 'Sleep', 'Lonely', 'Both']
    A(r"\scriptsize\setlength{\tabcolsep}{2pt}\begin{longtable}{llc" + "c" * len(cc) + r"}\toprule Country & Model & Intact & " + " & ".join(hd) + r"\\\midrule")
    RRm = RR[RR.model.isin(['GIST', 'XGBoost', 'XGBoost+mask'])].groupby(['test_country', 'model']).mean(numeric_only=True).reset_index()
    for _, r in RRm.iterrows():
        c, m = r.test_country, r.model
        A(f"{NAMES[c]} & {mn(m)} & {r.auroc_none:.3f} & " + " & ".join(f"{r['auroc_' + k] - r.auroc_none:+.3f}" if ('auroc_' + k) in r and pd.notna(r['auroc_' + k]) else "--" for k in cc) + r"\\")
    A(r"\bottomrule\end{longtable}\normalsize")
    A(r"\par\noindent Change in AUROC relative to the intact questionnaire, mean of three seeds. Sleep: worry-related sleep loss; Both: loneliness and sleep loss.")
# ---------------- S10
CD = pd.read_csv(RV + 'country_diffs.csv'); MA = pd.read_csv(RV + 'meta_analysis.csv')
A(r"\section*{Table S10. AUROC in each held-out country (five seeds) and unrounded differences from GIST}")
P = CD.pivot(index='country', columns='comparator', values='auroc_comp'); P.insert(0, 'GIST', CD.groupby('country').auroc_gist.first())
Dd = CD.pivot(index='country', columns='comparator', values='diff')
A(r"\small\begin{tabular}{lccccc|cccc}\toprule & \multicolumn{5}{c|}{AUROC} & \multicolumn{4}{c}{GIST minus comparator}\\ Country & GIST & XGBoost & LightGBM & Log. reg. & Set Tr. & XGBoost & LightGBM & Log. reg. & Set Tr.\\\midrule")
for c in P.index:
    A(f"{NAMES[c]} & " + " & ".join(f"{P.loc[c, m]:.4f}" for m in ['GIST', 'XGBoost', 'LightGBM', 'LogReg', 'SetTransformer']) + " & " +
      " & ".join(f"{Dd.loc[c, m]:+.4f}" for m in ['XGBoost', 'LightGBM', 'LogReg', 'SetTransformer']) + r"\\")
A(r"\midrule Mean & " + " & ".join(f"{P[m].mean():.4f}" for m in ['GIST', 'XGBoost', 'LightGBM', 'LogReg', 'SetTransformer']) + " & " + " & ".join(f"{Dd[m].mean():+.4f}" for m in ['XGBoost', 'LightGBM', 'LogReg', 'SetTransformer']) + r"\\")
A(r"GIST ahead & & & & & & " + " & ".join(f"{int((Dd[m] > 0).sum())}/16" for m in ['XGBoost', 'LightGBM', 'LogReg', 'SetTransformer']) + r"\\\bottomrule\end{tabular}\par\vspace{0.6em}")
A(r"\small\begin{tabular}{lccccccc}\toprule Comparator & Pooled $\Delta$ & 95\% CI & 90\% CI & 95\% PI & $I^2$ & TOST $p$ ($\pm$0.01) & Wilcoxon $p$\\\midrule")
WP = {'XGBoost': '0.058', 'LightGBM': '0.051', 'LogReg': '1.00', 'SetTransformer': '--'}
for _, r in MA.iterrows():
    A(f"{mn(r.comparator)} & {r.pooled:+.4f} & {r.lo95:+.4f}, {r.hi95:+.4f} & {r.lo90:+.4f}, {r.hi90:+.4f} & {r.pi_lo:+.4f}, {r.pi_hi:+.4f} & {r.I2:.2f} & {max(r['p_tost_0.01'], 1e-4):.4f} & {WP[r.comparator]}" + r"\\")
A(r"\bottomrule\end{tabular}\normalsize")
A(r"\par\noindent DerSimonian--Laird random-effects meta-analysis of the per-country paired differences, with PSU-bootstrap standard errors. TOST $p$ shown as 0.0001 when smaller. Wilcoxon signed-rank $p$ on unrounded values.")
# ---------------- S11 / S12 temporal
T = pd.read_csv(R + 'temporal_summary.csv'); DN = {'pooled': 'Pooled', 'nohist': 'No history', 'ownwave': 'Own wave'}; TN = {'BRN_2019': 'Brunei 2019', 'PHL_2019': 'Philippines 2019', 'THA_2021': 'Thailand 2021'}
A(r"\section*{Table S11. Temporal validation (post hoc): later-wave performance by training design (three seeds)}")
A(r"\small\begin{longtable}{lllccccc}\toprule Target & Design & Model & AUROC (95\% CI) & ECE & Slope & Obs. prev. & Mean pred.\\\midrule")
for (tt, dd), g in T.groupby(['target', 'design'], sort=False):
    for _, r in g.iterrows(): A(f"{TN[tt]} & {DN[dd]} & {mn(r.model)} & {r.auroc:.3f} ({r.lo:.3f}--{r.hi:.3f}) & {r.ece:.3f} & {r.slope:.2f} & {r.obs_prev:.3f} & {r.mean_pred:.3f}" + r"\\")
A(r"\bottomrule\end{longtable}\normalsize")
A(r"\par\noindent Prevalence and mean prediction survey-weighted (Table V rounds the same prevalence to one decimal).\par\vspace{0.6em}")
H = pd.read_csv(RV + 'temporal_contrasts_holm.csv')
A(r"\noindent\textit{Contrasts with Holm adjustment within each family.}\par")
A(r"\small\begin{longtable}{llcccc}\toprule Family & Target: contrast & $\Delta$AUROC (95\% CI) & $p$ & Holm $p$\\\midrule")
for _, r in H.sort_values(['family', 'target']).iterrows():
    A(f"{r.family} & {TN[r.target]}: {esc(r.contrast)} & {r['diff']:+.4f} ({r.lo:+.4f}, {r.hi:+.4f}) & {r.p:.3f} & {r.p_holm_family:.3f}" + r"\\")
A(r"\bottomrule\end{longtable}\normalsize")
D2 = pd.read_csv(R + 'temporal_drift.csv'); RC = pd.read_csv(R + 'temporal_recal.csv')
A(r"\section*{Table S12. Temporal drift (models trained without the target country) and intercept recalibration on $n$ later-wave students}")
A(r"\small\begin{tabular}{llcccc}\toprule Target & Model & AUROC earlier & AUROC later & ECE earlier & ECE later\\\midrule")
for (tt, m), g in D2.groupby(['target', 'model'], sort=False):
    e = g.iloc[0]; l = g.iloc[1]; A(f"{TN[tt]} & {mn(m)} & {e.auroc:.3f} ({e.lo:.3f}--{e.hi:.3f}) & {l.auroc:.3f} ({l.lo:.3f}--{l.hi:.3f}) & {e.ece:.3f} & {l.ece:.3f}" + r"\\")
A(r"\bottomrule\end{tabular}\par\vspace{1em}")
A(r"\begin{longtable}{llcccc}\toprule Target & Model & ECE before & ECE, $n$=100 & ECE, $n$=200 & ECE, $n$=500\\\midrule")
for (tt, m), g in RC.groupby(['target', 'model'], sort=False):
    g = g.set_index('n'); A(f"{TN[tt]} & {mn(m)} & {g.loc[200, 'ece_raw']:.3f} & " + " & ".join(f"{g.loc[n, 'ece_icpt']:.3f}" for n in [100, 200, 500]) + r"\\")
A(r"\bottomrule\end{longtable}\normalsize")
# ---------------- S13 thresholds + ECE
TH = pd.read_csv(RV + 'thresholds_primary.csv'); CP = pd.read_csv(RV + 'calibration_primary.csv').set_index(['target', 'model'])
A(r"\section*{Table S13. Decision metrics at fixed thresholds and ECE in the primary targets (seed-averaged predictions)}")
A(r"\small\begin{longtable}{llcccccccc}\toprule Target & Model & ECE & Threshold & Flagged & Sens. & Spec. & PPV & NPV & Net benefit\\\midrule")
for (tc, m), g in TH.groupby(['target', 'model'], sort=False):
    for k, (_, r) in enumerate(g[g.threshold.isin([0.1, 0.2, 0.3])].iterrows()):
        A(f"{NAMES[tc] if k == 0 else ''} & {mn(m) if k == 0 else ''} & {CP.loc[(tc, m), 'ece']:.3f} & {r.threshold:.2f} & {r.flagged:.3f} & {r.sens:.3f} & {r.spec:.3f} & {r.ppv:.3f} & {r.npv:.3f} & {r.net_benefit:.4f}".replace(f"& {CP.loc[(tc, m), 'ece']:.3f} &", "& " + (f"{CP.loc[(tc, m), 'ece']:.3f}" if k == 0 else "") + " &") + r"\\")
A(r"\bottomrule\end{longtable}\normalsize")
A(r"\par\noindent ECE: ten quantile bins on seed-averaged predictions. Table III and Fig.~S1 report the mean of single-seed ECEs, which can differ in the third decimal.")
# ---------------- S14 nonresponse
NR = pd.read_csv(RV + 'nonresponse_risk.csv')
A(r"\section*{Table S14. Ideation prevalence among students who skipped versus answered each item (source surveys that fielded the item)}")
A(r"\small\begin{longtable}{lrrccc}\toprule Item & Surveys & Skipped ($n$) & Prev. skipped & Prev. answered & Ratio\\\midrule")
for _, r in NR.iterrows(): A(f"{esc(r['item'])} & {r.surveys} & {r.n_skipped:,} & {r.prev_skipped:.3f} & {r.prev_answered:.3f} & {r.ratio:.2f}" + r"\\")
A(r"\bottomrule\end{longtable}\normalsize")
A(r"\par\noindent Unweighted, all 19 surveys pooled; a survey counts if $\ge$50\% of its students answered the item. Underweight, overweight and obese derive from the same height and weight measurement.")
# ---------------- S15 no symptom + XGB+mask calibration + stratified bootstrap
A(r"\section*{Table S15. Sensitivity analyses in the primary targets (post hoc)}")
if len(DR):
    DS = pd.read_csv(RV + 'deep_summary.csv')
    ns = DS[DS.model.str.endswith('noSymptoms')]
    if len(ns):
        A(r"\noindent\textit{(a) Without loneliness and worry-related sleep loss (three seeds, seed-averaged predictions, as in the main text).}\par\small\begin{tabular}{lllcccc}\toprule Target & Model & AUROC (95\% CI) & $\Delta$ vs all items (95\% CI) & ECE & Mean pred. & Observed\\\midrule")
        for _, r in ns.sort_values(['target', 'model']).iterrows():
            b = r.model.replace('-noSymptoms', '')
            A(f"{NAMES[r.target]} & {mn(b)} & {r.auroc:.3f} ({r.lo:.3f}--{r.hi:.3f}) & {r.diff_vs_ref:+.3f} ({r.diff_lo:+.3f}, {r.diff_hi:+.3f}) & {r.ece:.3f} & {r.mean_pred:.3f} & {r.prev:.3f}" + r"\\")
        A(r"\bottomrule\end{tabular}\normalsize\par\vspace{0.6em}")
cm = glob.glob(RV + 'calib_mask_*.csv')
if cm:
    C2 = pd.concat([pd.read_csv(f) for f in cm]).drop_duplicates(['target', 'model'])
    A(r"\noindent\textit{(b) Calibration with and without training-time masking (five seeds, seed-averaged predictions).}\par\small\begin{tabular}{llcccccc}\toprule Target & Model & AUROC & Observed & Mean pred. & O:E & CITL & ECE\\\midrule")
    for _, r in C2.sort_values(['target', 'model']).iterrows():
        A(f"{NAMES[r.target]} & {mn(r.model)} & {r.auroc:.3f} & {r.prev:.3f} & {r.mean_pred:.3f} & {r.OE:.2f} & {r.citl:+.2f} & {r.ece:.3f}" + r"\\")
    A(r"\bottomrule\end{tabular}\normalsize\par\vspace{0.6em}")
SB = pd.read_csv(RV + 'stratified_bootstrap.csv')
A(r"\noindent\textit{(c) PSU bootstrap with and without stratification (GIST minus comparator).}\par\small\begin{tabular}{lllccc}\toprule Target & Comparator & Bootstrap & $\Delta$AUROC & 95\% CI & PSUs / strata\\\midrule")
for _, r in SB.iterrows(): A(f"{NAMES[r.target]} & {mn(r.comparator)} & {r.bootstrap} & {r['diff']:+.4f} & {r.lo:+.4f}, {r.hi:+.4f} & {r.n_psu} / {r.n_strata}" + r"\\")
A(r"\bottomrule\end{tabular}\normalsize")
PC = RV + 'provenance_country.csv'
if os.path.exists(PC):
    PCd = pd.read_csv(PC); PT = pd.read_csv(RV + 'provenance_tests.csv')
    A(r"\section*{Table S16. Coding never-asked items (post hoc; XGBoost, 16 held-out countries, three seeds)}")
    A(r"\noindent XGB: missing values only. +mask: two training copies with items hidden at random ($p=0.15$). +modmask: two copies with whole modules hidden at random ($p=0.15$ per module and student). +prov: +modmask plus a not-fielded flag per item (1 when the student's survey did not ask the item, or the module was hidden); skipped items keep flag 0. At test time never-asked or hidden items carry flag 1.\par")
    A(r"\small\begin{tabular}{lcccc}\toprule Mean over 16 countries & XGB & +mask & +modmask & +prov\\\midrule")
    MM = ['XGB', 'XGB+mask', 'XGB+modmask', 'XGB+prov']; g = PCd.groupby('model').mean(numeric_only=True)
    for lab, col in [('AUROC, intact', 'auroc_none'), ('$|\\log$ O:E$|$, intact', 'abslogOE'), ('Shift in mean prediction: sleep loss hidden', 'shift_worry_sleep'), ('\\quad loneliness hidden', 'shift_lonely'), ('\\quad both hidden', 'shift_lonely+worry_sleep'), ('\\quad social module hidden', 'shift_social'), ('\\quad substance module hidden', 'shift_substance'), ('Change in AUROC: both hidden', 'd_lonely+worry_sleep'), ('\\quad social module hidden', 'd_social')]:
        A(lab + " & " + " & ".join(f"{g.loc[m, col]:+.4f}" if col.startswith(('shift', 'd_')) else f"{g.loc[m, col]:.4f}" for m in MM) + r"\\")
    A(r"\bottomrule\end{tabular}\normalsize\par\vspace{0.4em}")
    A(r"\small\begin{tabular}{llcccc}\toprule Country & Model & Observed & AUROC & O:E intact & O:E, both symptom items hidden\\\midrule")
    FO = pd.read_csv(RV + 'provenance_focus.csv')
    for _, r in FO.sort_values(['test_country', 'model']).iterrows():
        A(f"{NAMES[r.test_country]} & {r.model} & {r.prev:.3f} & {r.auroc_none:.3f} & {r.OE:.2f} & {r.OE_both_hidden:.2f}" + r"\\")
    A(r"\bottomrule\end{tabular}\normalsize\par\noindent Wilcoxon tests across countries: " + "; ".join(f"{esc(r.test).replace('|', '$|$')}: mean {r['mean']:+.4f}, {r.n_pos}/16 positive, $p={r.p:.2g}$" for _, r in PT.iterrows()) + ".\\par")
FM = RV + 'ft16_meta.csv'
if os.path.exists(FM):
    FMd = pd.read_csv(FM); FC = pd.read_csv(RV + 'ft16_calibration.csv'); FD = pd.read_csv(RV + 'ft16_country_diffs.csv')
    A(r"\section*{Table S17. FT-Transformer across the 16 held-out countries (post hoc, seed 0)}")
    A(r"\noindent FT-Transformer, GIST and XGBoost with the seed-0 split; paired PSU bootstrap (500 resamples) per country, DerSimonian--Laird pooling. One seed only, to limit computation; the five-seed GIST--XGBoost comparison is in the main text.\par")
    A(r"\small\begin{tabular}{lcccccc}\toprule FT-Transformer minus & Pooled $\Delta$AUROC & 95\% CI & 95\% PI & $I^2$ & TOST $p$ ($\pm$0.01 / $\pm$0.005) & FT ahead\\\midrule")
    for _, r in FMd.iterrows():
        A(f"{mn(r.comparator)} & {r.pooled:+.4f} & {r.lo95:+.4f}, {r.hi95:+.4f} & {r.pi_lo:+.4f}, {r.pi_hi:+.4f} & {r.I2:.2f} & {r['p_tost_0.01']:.3f} / {r['p_tost_0.005']:.3f} & {int(r.n_ahead)}/16" + r"\\")
    A(r"\bottomrule\end{tabular}\normalsize\par\vspace{0.4em}")
    W = FC.pivot(index='country', columns='model', values='auroc'); O = FC.pivot(index='country', columns='model', values='OE')
    A(r"\small\begin{tabular}{lcccccc}\toprule Country & \multicolumn{3}{c}{AUROC} & \multicolumn{3}{c}{O:E}\\ & FT & GIST & XGBoost & FT & GIST & XGBoost\\\midrule")
    for c in W.index:
        A(f"{NAMES[c]} & {W.loc[c,'FT-Transformer']:.3f} & {W.loc[c,'GIST']:.3f} & {W.loc[c,'XGBoost']:.3f} & {O.loc[c,'FT-Transformer']:.2f} & {O.loc[c,'GIST']:.2f} & {O.loc[c,'XGBoost']:.2f}" + r"\\")
    g = FC.assign(a=np.abs(np.log(FC.OE))).groupby('model').agg(auroc=('auroc','mean'), a=('a','mean'))
    A(r"\midrule Mean & " + " & ".join(f"{g.loc[m,'auroc']:.3f}" for m in ['FT-Transformer','GIST','XGBoost']) + r" & \multicolumn{3}{c}{mean $|\log$ O:E$|$: " + ", ".join(f"{g.loc[m,'a']:.3f}" for m in ['FT-Transformer','GIST','XGBoost']) + r"}\\")
    A(r"\bottomrule\end{tabular}\normalsize")
AR = RV + 'anchor_runs.csv'
if os.path.exists(AR):
    ARd = pd.read_csv(AR); AT = pd.read_csv(RV + 'anchor_tests.csv')
    A(r"\section*{Table S18. Label-free prevalence anchoring (post hoc; stored seed-averaged predictions)}")
    A(r"\noindent All predictions are shifted by one constant on the logit scale so that their mean equals the anchor. Anchor: the target survey's weighted prevalence (the kind of figure GSHS fact sheets publish); the same value misstated by $-20\%$ or $+25\%$; for resurveyed countries, the previous wave's weighted prevalence. ICI: integrated calibration index; NB: net benefit at a 10\% threshold. AUROC is unchanged by construction.\par")
    ALo = ARd[ARd.setting == 'LOCO']; ag = ALo.groupby(['model', 'scenario']).mean(numeric_only=True)
    SC = [('none', 'No update'), ('anchor', 'Anchor'), ('anchor_x0.8', r'Anchor $-20\%$'), ('anchor_x1.25', r'Anchor $+25\%$')]
    A(r"\small\begin{tabular}{llcccc}\toprule \multicolumn{6}{l}{(a) Mean over 16 held-out countries}\\ Model & Setting & $|\log$ O:E$|$ & ECE & ICI & NB\\\midrule")
    for m in ['GIST', 'XGBoost', 'LightGBM', 'LogReg']:
        for k, lab in SC:
            r = ag.loc[(m, k)]; A(f"{mn(m)} & {lab} & {r.abslogOE:.3f} & {r.ece:.3f} & {r.ici:.3f} & {r.nb10:.4f}" + r"\\")
    A(r"\bottomrule\end{tabular}\normalsize\par\noindent Anchor against no update (Wilcoxon over 16 countries): " + "; ".join(f"{mn(r.model)} {r.metric.replace('abslogOE','$|\\log$ O:E$|$').replace('nb10','NB').replace('ici','ICI').replace('ece','ECE')} {r.mean_change:+.4f}, better in {int(r.improved)}/16, $p={r.p:.2g}$" for _, r in AT.iterrows()) + ".\\par\\vspace{0.4em}")
    ATe = ARd[ARd.setting == 'temporal']
    A(r"\small\begin{tabular}{llcccccc}\toprule \multicolumn{8}{l}{(b) Resurveyed countries (models trained on surveys up to 2016)}\\ Target & Model & Observed & Anchor (current / previous wave) & O:E none & ICI none & ICI anchor & ICI previous-wave anchor\\\midrule")
    for (t, m), d in ATe.groupby(['target', 'model']):
        d = d.set_index('scenario')
        A(f"{t.replace('_', ' ')} & {mn(m)} & {d.loc['none','observed']:.3f} & {d.loc['anchor','anchor']:.3f} / {d.loc['anchor_prev_wave','anchor']:.3f} & {d.loc['none','OE']:.2f} & {d.loc['none','ici']:.3f} & {d.loc['anchor','ici']:.3f} & {d.loc['anchor_prev_wave','ici']:.3f}" + r"\\")
    A(r"\bottomrule\end{tabular}\normalsize")
# ---------------- Fig S1
A(r"\section*{Figure S1. Value of labelled students from the target country (post hoc)}")
A(r"\begin{center}\includegraphics[width=0.9\textwidth]{fig4_local_labels.pdf}\end{center}")
A(r"\par\noindent Left: AUROC of transferred models against a logistic regression trained only on $k$ local students (shaded: 2.5th--97.5th percentile over 100 draws). Right: expected calibration error after intercept recalibration on $k$ local students; thin horizontal lines show the ECE before recalibration.")
A(r"\section*{Figure S2. Architecture of GIST}")
A(r"\begin{center}\includegraphics[width=0.85\textwidth]{fig1_gist.pdf}\end{center}")
A(r"\par\noindent (a) Countries field different item subsets. (b) Each answered item becomes one token; unasked items produce none. (c) An item graph from the training countries contextualises item embeddings through a GCN. (d) The graph adds a per-head attention bias. (e) The [CLS] representation gives the predicted risk.")
A(r"\end{document}")
open(OUT, 'w').write("\n".join(L)); print('ok', OUT)
