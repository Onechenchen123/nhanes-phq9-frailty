# Reproducible analysis code: PHQ-9 depressive symptoms and deficit-accumulation frailty (NHANES 2005–2018)

This repository contains the analysis code and derived analysis datasets for a cross-sectional study of depressive symptom severity (PHQ-9) and a 42-item deficit-accumulation frailty index among US adults aged 60 years or older in NHANES 2005–2018.

**Manuscript:** *Depressive symptoms and deficit-accumulation frailty in older US adults: a non-linear association in NHANES 2005–2018* (revised manuscript under peer review).
**Author and maintainer:** Wang Chenchen (@Onechenchen123).
**Snapshot date:** 23 December 2026.

The code is shared to support verification and reproducibility of the revised analyses. It is not a clinical tool.

## Repository layout

| Path | Contents |
|---|---|
| `scripts/main_tables.py` | Weighted logistic Models 1–4, categorical and binary PHQ-9 exposures, and sensitivity analyses (Table 2; sensitivity table). Full Model 4 with corrected race/ethnicity coding. |
| `scripts/rcs_model.py` | Restricted cubic spline (RCS) analysis, Model 4, design-based Taylor-linearised variance; nonlinearity Wald test and selected ORs. Also shows the descriptive comparison with the original race coding. |
| `scripts/marginal_prevalence.py` | Model-standardised (g-computation) adjusted marginal prevalence and prevalence ratios from the Model 4 RCS model (Table S4; Figure 2 input). |
| `scripts/figure1_curve_data.py`, `scripts/plot_figure1.py` | Produce the dense RCS curve data and the revised Figure 1 (PNG/TIF, 300 dpi). |
| `scripts/plot_figure2.py` | Produce Figure 2 (adjusted marginal prevalence across PHQ-9 scores). |
| `scripts/antidepressant_sensitivity.py` | Extract recorded antidepressants from the raw RXQ_RX files and repeat Model 4 with antidepressant use added. |
| `scripts/fi_item_overlap_sensitivity.py` | Recompute the FI after removing sleep disturbance (SLQ050), nocturnal awakenings (HOD050), or both; refit Model 4. |
| `scripts/missing_data_sensitivity.py` | Complete-case sensitivity analysis (N = 10,114). |
| `scripts/item_level_analysis.py` | Reconstruct the nine PHQ-9 items from raw DPQ files; post hoc item-level and affective/somatic domain models. |
| `scripts/exploratory_segmented_analysis.py` | Piecewise logistic slope-change analysis with design-based variance and a PSU-within-stratum bootstrap (300 full-sample / 150 non-zero-sample resamples). |
| `scripts/r_survey_check.R` | Independent re-fit of Models 1–4 and the RCS model in R using `survey::svyglm`. |
| `scripts/additional_sensitivity_analyses.py` | Post-review sensitivity analyses: restricted 38-item and 18-item FIs removing overlapping self-rated/functional items; continuous FI linear regression; alternative RCS knot placements. Outputs `results/extra_sensitivity_results.json`. |
| `scripts/fetch_nhanes.py`, `scripts/build_dataset.py` | Download the public NHANES XPT files and reconstruct `out/analytic_all.csv` from raw data. |
| `out/analytic_all.csv` | Derived analytic dataset, N = 11,311 (68 columns; weighted, exposure, outcome, covariates and FI item columns). |
| `out/analytic_all_plus_antidep.csv` | Analytic dataset plus the derived binary recorded-antidepressant indicator (`anti_row`). |
| `out/analytic_all_plus_items.csv` | Analytic dataset plus the nine reconstructed PHQ-9 item scores (DPQ010–DPQ090). |
| `results/` | JSON/CSV outputs from the revised analyses and the R cross-check, including `extra_sensitivity_results.json`. |
| `figures/` | Revised Figure 1 and Figure 2 (PNG and TIF, 300 dpi), plus the dense curve data. |

## Data and environment

NHANES data are public and available from the US National Center for Health Statistics: https://wwwn.cdc.gov/nchs/nhanes/. The raw XPT files are not duplicated in this repository; the derived analysis datasets are provided so that every reported estimate can be reproduced directly. `scripts/fetch_nhanes.py D E F G H I J` downloads the required raw files into `data/`, and `python scripts/build_dataset.py` reconstructs the analytic dataset.

Tested with Python 3.12 (NumPy, pandas, matplotlib, Pillow) and R 4.6.2 with `survey` 4.5. See `requirements.txt`.

## Reproducing the main outputs

Run from the repository root:

```bash
python scripts/main_tables.py
python scripts/rcs_model.py
python scripts/marginal_prevalence.py
python scripts/figure1_curve_data.py
python scripts/plot_figure1.py
python scripts/plot_figure2.py
python scripts/fi_item_overlap_sensitivity.py
python scripts/missing_data_sensitivity.py
# These two extract derived variables from the raw NHANES files (downloaded by fetch_nhanes.py):
python scripts/antidepressant_sensitivity.py
python scripts/item_level_analysis.py
# Optional: the exploratory segmented analysis and bootstrap (slower):
python scripts/exploratory_segmented_analysis.py 300 150
# Independent R cross-check:
Rscript scripts/r_survey_check.R
# Additional sensitivity analyses (restricted FIs, continuous FI, alternative knots):
python scripts/additional_sensitivity_analyses.py
```

The output filenames and paths are fixed relative to the repository root.

## Analysis conventions (important for interpretation)

- Survey weights: `WTMEC2YR / 7`; strata `SDMVSTRA`; primary sampling units `SDMVPSU`; design-based Taylor-linearised variance.
- Frailty: FI ≥ 0.25. FI = deficit count / number of computable deficits; at least 34 of 42 items must be computable. All nine PHQ-9 items are required.
- Model 4: age, sex, race/ethnicity (non-Hispanic White as reference; corrected indicators), education (college graduate or above), marital status, family income-to-poverty ratio, BMI, current smoking, alcohol drinking, and any recreational physical activity; missing indicators as described in the manuscript.
- RCS: four knots at PHQ-9 scores 0, 1, 3, 12; reference PHQ-9 = 3; model 4; design-based variance. The nonlinearity test is a two-degree-of-freedom joint Wald test on the two nonlinear spline terms.
- The segmented analysis is exploratory. Its selected change point was unstable when zero-symptom participants were excluded and is not proposed as a threshold.
- All estimates are cross-sectional associations.

## Correction and version note

The submitted version contained RCS and marginal-prevalence results generated by an earlier analysis script. During preparation of the revision, an independent re-implementation in R revealed that the earlier Python spline basis function started its truncated-power terms at the wrong knot, making one basis column identically zero. The Python and R implementations were corrected to use both nonlinear RCS terms. Results in `results/`, `figures/`, and the revised manuscript reflect the corrected analysis. The conventional weighted logistic main results (e.g., Model 4 OR per 5 PHQ-9 points 2.467, 95% CI 2.26–2.69) were unchanged. Python and R point estimates, design-based standard errors and spline contrasts agree to at least three decimal places; see `results/r_survey_results.csv` and `results/rev_rcs_results.json`.

## Further post-review sensitivity analyses (23 December 2026)

`scripts/additional_sensitivity_analyses.py` was added after the initial public snapshot and writes `results/extra_sensitivity_results.json`. It reproduces the restricted frailty-index analyses (38-item index excluding general self-rated health, sleep disturbance, nocturnal awakenings and self-rated weight; 18-item index additionally excluding all 20 ADL limitations), the survey-weighted linear regression of continuous FI, and restricted cubic spline models under five knot placements. The updated main Figure 2 has the concise x-axis label "PHQ-9 score"; its technical explanation is in the manuscript figure legend. See the manuscript (v6) and Supplementary Tables S5 and S8 for reporting and interpretation.

## License

Code released under the MIT License (see `LICENSE`). Derived data are calculated from public NHANES data; please cite the NCHS NHANES source and follow its terms of use.
