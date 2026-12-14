# Transfer of adolescent suicidal ideation models across countries and survey waves

Code and aggregate results for the article *Transfer of Adolescent Suicidal Ideation Models Across
Countries and Survey Waves: An Equivalence Benchmark on School Health Surveys from 16 Asian Countries*
(submitted to IEEE Journal of Biomedical and Health Informatics).

**No GSHS microdata are included.** The WHO NCD Microdata Repository terms of use do not allow
redistribution. The `results/` folder holds only aggregate tables (per country, model and seed).
Per-student predictions (`*.npy`) and harmonised data (`*.parquet`) are excluded by `.gitignore`.

## Data
19 public-use Global School-based Student Health Surveys (GSHS) from South, South-East and East Asia,
fielded from 2012 onward: 118,743 students, 116,471 with the outcome. `code/surveys.csv` lists the
WHO catalogue ids. Download each file from
`https://extranet.who.int/ncdsmicrodata/index.php/catalog/<catalog_id>/get-microdata` after signing in
and accepting WHO's terms (research use only, no redistribution, no re-identification, cite the
source, send WHO a copy of any publication). Put the files in one folder and list them in
`code/manifest.csv` (file, country, year).

## Environment
Python 3.13, CPU only. `pip install -r requirements.txt` (exact versions used for the paper).
A full five-seed 16-country run takes several CPU hours on a laptop; no GPU is needed.

## Main steps
    cd code
    python test_harmonize.py                       # unit test of label matching (both GSHS conventions)
    python make_synthetic_smoke_test.py            # optional: checks the pipeline runs (synthetic data, not used in the paper)
    python prepare_data.py --manifest manifest.csv --data-dir DATA --out harmonised.parquet
    python run_loco.py --data harmonised.parquet --target suic_ideation --test-countries KHM VNM --seeds 0 1 2 3 4 --out results/

## Scripts and the analyses they produce
| Script | Analysis | Paper |
|---|---|---|
| `harmonize.py`, `prepare_data.py` | Item harmonisation by question label | Sec. III, Table I, Table S2 |
| `models.py`, `run_loco.py` | GIST and comparators, leave-one-country-out | Table II, Fig. 1 |
| `aggregate.py`, `aggregate_loco5.py`, `rev_analyses.py` | PSU bootstrap, random-effects meta-analysis, TOST | Sec. V-B, Table S10 |
| `extra_deep.py`, `grid_summary.py` | FT-Transformer, GIST tuning grid (3 seeds) | Sec. V-C, Table S3 |
| `robustness.py`, `robustness2.py`, `rev_summary.py` | Hiding modules and single items, 16 countries, 3 seeds | Table IV, Table S9 |
| `nonresponse_risk.py`, `calib_mask.py`, `ft_calib.py` | Item nonresponse and risk; masked training | Sec. V-D, Tables S14–S15 |
| `temporal.py`, `temporal_analyse.py`, `temporal_drift.py` | Later survey waves | Table V, Tables S11–S12 |
| `fewshot_recal.py` | Local labels for recalibration | Fig. S1 |
| `label_shift.py`, `label_shift_v2.py` | BCTS+EM and BBSE label-shift correction | Table S6 |
| `provenance.py`, `prov_summary.py` | Not-fielded flags and module masking, 16 countries, 3 seeds | Sec. V-D, Table S16 |
| `ft16_meta.py` | FT-Transformer across 16 countries (seed 0) | Sec. V-B, Table S17 |
| `anchor.py` | Label-free prevalence anchoring | Sec. V-F, Table S18 |
| `bias_check.py` | Attention-bias unit test and learned scales | Sec. V-C, Table S3 |
| `figures_v5.py`, `make_supplement_v5.py`, `make_docx.py` | Figures, supplement, Word version | — |

Several scripts use absolute input/output paths from the authors' environment near the top of the
file (`/home/claude/work/...`, `/mnt/project-files/...`); change them to your own folders.

## Literature search
`results/revision/lit_search_2026-12-14.csv` is the record-level screening log for Supplementary
Table S1 (categories: I included, N no external evaluation, E epidemiological, O other outcome or
population, C clinical population, M other data modality, R review, X unrelated).

## Citation
See `CITATION.cff`. Please also cite the WHO GSHS as required by its terms of use.

## License
MIT for code and aggregate tables (see `LICENSE`). GSHS data remain under WHO terms.
