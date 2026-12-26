# Corrected internal replication

Use these commands from the repository root with Python 3.12.16. The check reruns all 20 seeds against the committed CSV. Run it before regenerating the CSV.

```sh
python -m pip install numpy==2.3.5 pandas==2.2.3 scipy==1.17.0 scikit-learn==1.8.0
OPENBLAS_NUM_THREADS=1 python src/check_ijmi.py
OPENBLAS_NUM_THREADS=1 python src/ijmi.py
```

Input is data/nhanes_diabetes_cohort.csv, SHA256 6d39e23afdb6087a8028e77d5b6d695713e2fc237256738f7b0583469c99ae16.
Output is [seed-level results](results/ijmi_internal.csv). Original manuscripts, legacy scripts, LLM traces, figures and metrics are retained for provenance. Do not use their target attainment, confidence intervals, laboratory validation, attribution or narrative claims as corrected evidence.

## Design

The processed cohort contains 5,533 unique adults and 1,029 self-reported positives. This unweighted internal evaluation uses the supplied known_diabetes field. It cannot establish diabetes subtype, incidence, causal effects or clinical benefit. Source recoding still needs an audit against the original questionnaires.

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

The same self-report score evaluated against HbA1c ≥6.5 among measured test participants gave mean AUROC 0.7525. This exploratory proxy uses a single measurement and is sensitive to treatment. Glucose is entirely missing. Neither endpoint supplies external validation.

Exploratory net benefit uses (TP − FP × threshold/(1 − threshold))/n. At thresholds 0.10, 0.20, 0.30 and 0.50 it averaged 0.1212, 0.0713, 0.0270 and −0.0065. The 0.50 model threshold underperformed acting on nobody (zero). These hypothetical decisions concern an existing self-reported diagnosis. No clinical threshold is endorsed.

## Counterfactual verification

Search in tier order, then radius order (1, 1.5, 2 times the training subgroup's 90th percentile Mahalanobis radius). Tiers successively allow activity initiation, observed BMI and waist shifts, then observed blood pressure shifts. Enumerate binary states and minimize Euclidean change within the first feasible tier and radius. The continuous solver uses a Lagrange multiplier for the ellipsoid and solves the halfspace projection at each multiplier. The checker independently compares selected continuous solutions against SLSQP within that tier and radius and checks alternate states for improvements. It does not certify infeasibility of every skipped tier.

All 1,123 high-score test occurrences reached a rescored probability ≤0.5 within numerical tolerance. There were 587, 520 and 16 returns by tier. Only 673 (59.9%) used the original radius. The denominator counts repeated test appearances. Activity coding is provisional. Continuous shifts are in transformed coordinates without physiological or causal constraints. These examples are model perturbations only.

## Remaining evidence gaps

Raw feature reconstruction, external cohorts, survey design sensitivity, valid post-calibration attribution, drift and nonlinear benchmarks, regenerated LLM evidence and independent clinician assessment remain outstanding. The original GPU scripts still depend on legacy logic. Do not use them with these results.
