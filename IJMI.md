# NHANES replication and temporal evaluation

## Endpoint correction and cross-cycle results

The original processed outcome matches DIQ010 = 1 OR LBXGH ≥ 6.5 in all 5,533 records. Only 838 reported a diagnosis. Another 191 met the HbA1c criterion without reporting a diagnosis. The earlier internal results below concern the composite. Disregard the legacy self-report label in the root README and manuscripts. The HbA1c comparison below is circular and must not be used as validation.

The audit matched Current_Smoker to SMQ020 = 1 (2,232 lifetime smokers versus 972 reporting current smoking), Former_Smoker to SMQ020 = 2, Current_Drinker to ALQ111 = 1 (403 missing responses counted as zero), and both activity indicators to work activity PAQ605/620. These variables should not support behavioral recommendations.

### Reproduce the new experiment

Use the Python environment listed below and install xgboost-cpu==3.5.0 and lightgbm==4.7.0. Run from the repository root. The first command downloads public CDC XPT files to a local cache, logs input SHA256 values, checks recodes and compares 240 rows against [the saved results](results/temporal.csv). The second command regenerates the CSV. Keep the raw cache out of Git.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python src/temporal.py --check
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python src/temporal.py
```

Source files come from [CDC NHANES](https://wwwn.cdc.gov/nchs/nhanes/). Include examined adults aged 18+ with DIQ010 in 1, 2 or 3. Code a reported diagnosis as positive and no or borderline as negative. Exclude unknown responses, including four in 2017–18. Of 5,529 eligible development participants, 838 were positive. Fit age, BMI, waist circumference, income-to-poverty ratio and recorded sex only. This five-predictor analysis omits behavior and blood pressure to harmonize cycles. It evaluates classification and uncertainty only.

Use the split, training-control rank transform and calibration procedure below with 2017–18 data only. Each model has its own Platt mapping and group cutoffs. The two boosting models use 100 trees, depth 3 and learning rate 0.05. Evaluate each frozen fit on the same three other cohorts without recalibration. Check each AUROC by rank sum and each coverage by explicit prediction-set membership.

| Cycle | Test n per fit | LR AUROC | XGBoost | LightGBM |
|---|---:|---:|---:|---:|
| H 2013–14 | 5,921 | 0.7828 | 0.7940 | 0.7932 |
| I 2015–16 | 5,731 | 0.7741 | 0.7849 | 0.7844 |
| J 2017–18 internal | 1,106 | 0.7700 | 0.7807 | 0.7805 |
| L Aug 2021–Aug 2023 | 6,336 | 0.7508 | 0.7557 | 0.7553 |

In L, XGBoost overpredicted the observed proportion by 3.01 percentage points on average. Guarded coverage was 92.21% overall and 88.21% for the average within-split minimum across six groups. Mondrian achieved 91.31% and 87.72% with smaller sets (1.155 versus 1.193). Coverage guarantees cannot be assumed under temporal shift.

CSV bias is mean predicted probability minus observed prevalence. Weighted AUROC uses WTMEC2YR within each evaluation cycle for sensitivity. Other metrics are unweighted. No design-based inference or population prevalence estimates are intended. Repeated fits share participants. These are descriptive means, not independent replications or clinical outcomes. Historical H and I and later L are separate cross-sectional samples within NHANES. The counterfactual and narrative components have not undergone temporal validation.

## Earlier composite experiment


Use these commands from the repository root with Python 3.12.16. The check reruns all 20 seeds against the committed CSV. Run it before regenerating the CSV.

```sh
python -m pip install numpy==2.3.5 pandas==2.2.3 scipy==1.17.0 scikit-learn==1.8.0
OPENBLAS_NUM_THREADS=1 python src/check_ijmi.py
OPENBLAS_NUM_THREADS=1 python src/ijmi.py
```

Input is data/nhanes_diabetes_cohort.csv, SHA256 6d39e23afdb6087a8028e77d5b6d695713e2fc237256738f7b0583469c99ae16.
Output is [seed-level results](results/ijmi_internal.csv). Original manuscripts, legacy scripts, LLM traces, figures and metrics are retained for provenance. Do not use their target attainment, confidence intervals, laboratory validation, attribution or narrative claims as corrected evidence.

## Design

The processed cohort contains 5,533 unique adults and 1,029 composite positives. This unweighted internal evaluation uses the supplied known_diabetes field. It cannot establish diabetes subtype, incidence, causal effects or clinical benefit. Source recoding still needs an audit against the original questionnaires.

Seeds 0–19 use joint outcome and race/ethnicity stratification with approximately 50/15/15/20 percent for training, Platt scaling, conformal calibration and testing. The training controls define six continuous rank transforms with missing values assigned zero on the transformed scale. Gender and two activity indicators complete the nine predictors. The two smoking indicators are perfect complements and alcohol provenance is unclear. They are excluded and frozen out of recourse. The original_auc column adds these three fields back under the new splits. The no_activity_auc column drops both remaining behavioral fields.

The balanced logistic model and Platt mapping are frozen before conformity scoring. Scores are one minus the probability of the true class. Use rank ceil(0.9(n+1)), capped by the score upper bound when the rank exceeds n. The EB comparison estimates quantile variance by Gaussian kernel density and pools by inverse total variance. The guarded threshold takes the maximum of EB and the group order statistic. This guarantees set inclusion relative to Mondrian. Outcome-stratified partitions and repeated subjects warrant empirical interpretation of coverage. No simultaneous 90% subgroup guarantee is claimed.

## Results

Means across 20 overlapping splits are descriptive. AUROC was 0.7723 (split SD 0.0123), average precision 0.3850 and Brier score 0.1334. AUROC was 0.7711 with all original fields and 0.7690 without activity. Seed 0 AUROC was 0.7825 with a 95% test-participant percentile bootstrap interval of 0.7518–0.8114 (2,000 draws, fixed model). This interval applies only to seed 0.

| Method | Coverage | Mean per-split minimum | Mean set size | Singleton |
|---|---:|---:|---:|---:|
| Pooled | 90.32% | 85.22% | 1.226 | 77.39% |
| Mondrian | 90.83% | 87.48% | 1.236 | 76.44% |
| EB | 90.61% | 86.26% | 1.232 | 76.75% |
| Guarded EB | 91.82% | 88.16% | 1.267 | 73.34% |

Guarded EB improved the minimum over Mondrian in 11 splits, with fewer singleton predictions. The subgroup columns give separate empirical coverage for each method.

The composite score evaluated against HbA1c ≥6.5 among measured test participants gave mean AUROC 0.7525. This exploratory proxy uses a single measurement and is sensitive to treatment. Glucose is entirely missing. Neither endpoint supplies external validation.

Exploratory net benefit uses (TP − FP × threshold/(1 − threshold))/n. At thresholds 0.10, 0.20, 0.30 and 0.50 it averaged 0.1212, 0.0713, 0.0270 and −0.0065. The 0.50 model threshold underperformed acting on nobody (zero). These hypothetical decisions concern the composite endpoint. No clinical threshold is endorsed.

## Counterfactual verification

Search in tier order, then radius order (1, 1.5, 2 times the training subgroup's 90th percentile Mahalanobis radius). Tiers successively allow activity initiation, observed BMI and waist shifts, then observed blood pressure shifts. Enumerate binary states and minimize Euclidean change within the first feasible tier and radius. The continuous solver uses a Lagrange multiplier for the ellipsoid and solves the halfspace projection at each multiplier. The checker independently compares selected continuous solutions against SLSQP within that tier and radius and checks alternate states for improvements. It does not certify infeasibility of every skipped tier.

All 1,123 high-score test occurrences reached a rescored probability ≤0.5 within numerical tolerance. There were 587, 520 and 16 returns by tier. Only 673 (59.9%) used the original radius. The denominator counts repeated test appearances. Activity coding is provisional. Continuous shifts are in transformed coordinates without physiological or causal constraints. These examples are model perturbations only.

## Remaining evidence gaps

Full legacy preprocessing reconstruction, independent clinical cohorts, survey design sensitivity, valid post-calibration attribution, drift and nonlinear benchmarks, regenerated LLM evidence and independent clinician assessment remain outstanding. The original GPU scripts still depend on legacy logic. Do not use them with these results.
