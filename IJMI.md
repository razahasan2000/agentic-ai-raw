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

CSV bias is mean predicted probability minus observed prevalence. Weighted AUROC uses WTMEC2YR within each evaluation cycle for sensitivity. Other metrics are unweighted. The separate later survey analysis below adds weighted estimates and sampling intervals. Repeated fits share participants. These are descriptive means, not independent replications or clinical outcomes. Historical H and I and later L are separate cross-sectional samples within NHANES. The temporal perturbation analysis below is limited to anthropometric inputs. Narrative generation remains unevaluated across cycles.

## Later survey uncertainty and subgroup results

Run after temporal.py. Install matplotlib==3.10.8 for figures.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python src/uncertainty.py --check
python src/figures.py
```

Omit --check to regenerate [survey estimates](results/uncertainty.csv) and [unweighted group summaries](results/later_groups.csv). Figure generation also requires monitor.csv.

For August 2021–August 2023 only, we constructed 16 balanced half-samples using a Hadamard matrix with one column per masked stratum. We doubled WTMEC2YR for one unit per stratum and zeroed the other. Each replicate averages over the same 20 fits. Standard errors use root mean squared differences from the full weighted estimate. Paired contrasts use common replicates. Approximate 95% intervals use 15 degrees of freedom and exclude development uncertainty.

Weighted XGBoost minus logistic AUROC was 0.0030 (−0.0056 to 0.0117) and the Brier difference was −0.00283 (−0.00423 to −0.00143). The XGBoost guard gained 0.72 percentage points of weighted coverage (0.60 to 0.84) and added 0.030 labels per prediction (0.027 to 0.032).

The unweighted range across six group means grew from 4.42 to 5.15 percentage points. Coverage among non-Hispanic Black participants rose from 87.93% to 88.28%. The corresponding increase among non-Hispanic White participants was from 92.13% to 93.43%. These are descriptive comparisons.

![Later XGBoost subgroup coverage and frequency of ambiguous predictions](results/coverage.png)

![Later logistic simulation feasibility by cutoff and radius](results/thresholds.png)

## Temporal model perturbations and feature importance

Use the five-predictor experiment above. Generate results only after reproducing temporal.csv. The checker repeats all fits, rescoring and permutation tests, compares AUROCs to temporal.csv, compares all outputs to [recourse.csv](results/recourse.csv), and cross-checks nontrivial constrained projections with SciPy SLSQP.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python src/recourse.py --check
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python src/recourse.py
```

Start with test scores above 0.50. Only observed BMI and waist coordinates can change. Age, income, recorded sex and missing coordinates stay fixed. Training data determine each group's Ledoit–Wolf covariance, centroid and 90th-percentile Mahalanobis radius. Minimize Euclidean change in the transformed space. Every accepted candidate must score at most 0.50 within numerical tolerance upon rescoring by the calibrated model.

- **plain** projects onto the logistic decision boundary without checking plausibility.
- **filter** retains that projection only inside the original ellipsoid.
- **strict** solves the joint problem inside that ellipsoid. The minimum Mahalanobis distance over the target halfspace independently determines feasibility.
- **relaxed** tries the original radius, then multipliers 1.5 and 2 in order, stopping at the first feasible radius.
- **pair** searches complete BMI and waist pairs observed together in the same demographic group's training sample within the original ellipsoid. Both test coordinates must be observed. This baseline works for all three models. Continuous projections apply only to logistic regression.

Rates below pool test appearances across the 20 fits. Each appearance above threshold counts in the denominator even if measurements are missing. The CSV reports counts and sums of Euclidean norms for successful cases. Divide each norm sum by its corresponding success count. Empty method fields denote inapplicable comparisons. The paired baseline has stricter eligibility. The complete column allows a separate denominator for that method.

| Cycle | LR high | LR filtered | LR strict | LR relaxed | LR pair | XGB pair | LightGBM pair |
|---|---:|---:|---:|---:|---:|---:|---:|
| H | 2,943 | 44.78% | 64.42% | 95.31% | 57.87% | 94.71% | 93.94% |
| I | 3,208 | 40.90% | 63.00% | 96.95% | 58.29% | 94.26% | 93.58% |
| J | 765 | 40.00% | 64.31% | 93.73% | 60.13% | 92.15% | 90.29% |
| L | 3,264 | 47.46% | 71.72% | 95.62% | 67.80% | 94.51% | 94.59% |

In cycle L, strict optimization returned 2,341 solutions versus 1,549 after filtering, a gain of 792 out of 3,264 high-score appearances. It improved on filtering in all 20 fits (12.50 to 32.84 percentage points per split). Relaxation returned 780 more, leaving 143 unresolved. The pair baseline succeeded in 2,213 of 2,886 eligible complete cases (76.68%). The denominator including incomplete cases is 3,264. XGBoost and LightGBM used their own high-score subsets (1,384 and 1,404 appearances). Do not use pair percentages to rank models head to head. Five of the 240 model-cycle-split combinations produced no scores above 0.50. These contribute zero appearances to the pooled denominators.

A separate local check minimized the logistic score over each ellipsoid slice using the support function of the ellipse. The counts agreed for both the original and doubled radius in all 80 cycle-split combinations.

The continuous solutions can extrapolate outside observed measurement ranges. Even a training pair can be inappropriate for a particular individual. Score changes do not establish a feasible intervention, a reduction in future disease, or a change to a past diagnosis.

### Held-out permutation importance

Each drop column is the original AUROC minus the mean AUROC after five random row permutations of the indicated predictor block. The same permutations are used across models within each split. Permuting BMI and waist jointly preserves their pairing. Values below are means over the 20 model fits evaluated on the August 2021–August 2023 sample.

| Model | Age | BMI and waist | Income ratio | Recorded sex |
|---|---:|---:|---:|---:|
| LGBM | 0.1657 | 0.0834 | 0.0075 | 0.0009 |
| LR | 0.1376 | 0.0969 | 0.0032 | 0.0008 |
| XGB | 0.1668 | 0.0824 | 0.0075 | 0.0008 |

These descriptive comparisons measure model reliance. Correlated predictors and unrealistic combinations after shuffling can affect magnitudes. No individual explanations, significance tests or causal effects follow from these estimates.

## Threshold sensitivity and distribution shift

After the temporal and perturbation studies, run these checks in the same environment. Omit --check to regenerate the CSVs.

```sh
OPENBLAS_NUM_THREADS=1 python src/monitor.py --check
python src/trace_audit.py --check
```

[Monitoring results](results/monitor.csv) cover four cycles, five illustrative thresholds and 20 frozen logistic models. Above each cutoff we minimize the logit over the subgroup ellipsoid slice allowing only observed BMI and waist coordinates to change. Empty slices fail. Strict, radius15 and relaxed count feasible scores at or below the target within 1, 1.5 and 2 times the training radius. The 0.50 high-score, strict and relaxed counts matched the independent projection study for all 80 splits.

### August 2021–August 2023

| Cutoff | Flagged | Sensitivity | Precision | Strict | 1.5× | 2× | Net benefit | All |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 61.58% | 91.67% | 20.44% | 82.23% | 87.79% | 94.38% | 0.07143 | 0.04146 |
| 0.20 | 27.77% | 55.75% | 27.56% | 79.24% | 93.37% | 96.74% | 0.02626 | -0.07836 |
| 0.30 | 11.36% | 25.16% | 30.40% | 64.47% | 92.20% | 94.01% | 0.00065 | -0.23241 |
| 0.40 | 5.47% | 11.06% | 27.76% | 66.08% | 90.44% | 91.79% | -0.01116 | -0.43782 |
| 0.50 | 2.58% | 4.85% | 25.86% | 71.72% | 94.55% | 95.62% | -0.01244 | -0.72538 |

Ratios pool repeated test appearances. Changing the cutoff changes both the target and population flagged. Mean net benefit uses (TP − FP × cutoff/(1 − cutoff))/n. All flags everyone and none gives zero. At 0.40 and 0.50, net benefit averaged below zero. This exploratory decision analysis concerns an existing self-reported diagnosis. It cannot establish a clinical action threshold.

### Drift diagnostics

The ks columns report two-sample Kolmogorov–Smirnov distances for transformed predictors and predictions against each training sample. Outside is the proportion beyond the training subgroup radius. These label-free summaries repeat across thresholds. In L, income ratio showed the largest mean difference (0.1081), followed by age (0.0825). The outside fraction remained near 10% across cycles. These descriptive differences do not establish calibrated alarm thresholds.

## Narrative verifier audit

[Audit results](results/trace_audit.csv) reproduce every recorded check and pass decision for 344 archived responses per model. Full-agentic final pass counts were 81/86 and 86/86. The original code checks risk, coverage and subgroup substrings and a short forbidden-word list. It always marks counterfactual matching true and never compares prediction sets. Withdraw the zero-hallucination claim.

For each model, use the 86 archived loop1 prompts to construct five-field JSON references and ten single-error variants each. The models share cases. In each run the original verifier accepted 602/860 corrupted records. It missed wrong prediction sets, missing counterfactual objects, empty changes, altered magnitudes, wrong tiers, wrong radii and extra numbers. It rejected the tested risk, coverage and subgroup alterations. The 70% figure describes balanced synthetic tests only.

Exact JSON comparison passed 86/86 intact records per run and rejected all mutations. It rejects duplicate keys and trailing text. This checks agreement with supplied evidence only. Blank exact-pass fields indicate no evaluation of archived prose with this structured comparator. The archive audit did not regenerate the original free-text outputs. Corrected source evidence and independent review remain necessary.

## Controlled Qwen transcription and deterministic rendering

The new experiment tests transfer of six fields from computed evidence to a fixed record. It does not reproduce the earlier free-text task. The model receives no identifier or demographic label. It copies the initial score, guarded prediction-set labels, simulated score, transformed BMI and waist changes and radius multiplier in that order. Values are delimited by vertical bars. The label string 01 represents both possible classes. NA means unavailable and held fixed. An exact comparison after stripping surrounding whitespace rejects extra fields, omissions, changed numbers and formatting deviations.

Each model gets one greedy attempt and, upon rejection, one new prompt with an example format. The retry does not see the previous answer. After a second rejection the system uses the reference record. A deterministic renderer produces the final text. The direct template uses the same renderer with no model call, so identical output after fallback is expected by construction. This test cannot demonstrate a clinical or linguistic advantage of Qwen.

### Evidence and checks

The seed-3 internal test set contains 37 scores above 0.50. All 37 had a feasible simulation and a prediction set containing both classes. Only 24 met the original radius. These cases differ from the archived 86 and give no test of copying singleton sets. We use the unrounded calibrated model for all feasibility decisions.

Across 20 internal splits, the renderer was checked on 717 feasible records from 765 high-score test appearances. The 48 infeasible cases were counted as abstentions and received no simulated result. Only the 37 seed-3 cases went through Qwen. Six single-field replacements, an omitted field and an extra field were rejected for each of the 717 records. Of those records, 671 had both prediction labels and 67 had a missing BMI or waist coordinate. Reapplying three-decimal changes gave a score above the threshold by more than 1e-10 in 350 records. The largest overshoot was 0.0094 percentage points. Rendered text cautions that rounded values may miss the cutoff.

### Local results

| Qwen2.5 Instruct Q4_K_M | First exact | Recovered by retry | Template fallback | Model calls |
|---|---:|---:|---:|---:|
| 1.5B | 31/37 | 0/6 | 6/37 | 43 |
| 7B | 0/37 | 37/37 | 0/37 | 74 |

The 1.5B mismatches were all formatting-only on both attempts. The 7B first attempts had 35 malformed records and two records with a changed or missing field. The retry example used the same 01 label string as every tested case. Prompt dependence and this lack of label variation preclude generalizing the retry result. Both runs were performed once, followed by replay against reconstructed evidence. A template alone produced the same final wording without inference. These results support a deterministic baseline and do not substantiate a claim of hallucination-free clinical prose.

[Evidence checks](results/narrative_checks.csv) · [1.5B counts](results/qwen_1.5B.csv) · [7B counts](results/qwen_7B.csv) · [1.5B formatting](results/format_1.5B.csv) · [7B formatting](results/format_7B.csv)

### Reproduction

Use the temporal study environment with llama-cpp-python 0.3.38, six CPU threads and no GPU layers. Obtain the Q4_K_M files from [Qwen 1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) and [Qwen 7B](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF). Store the 1.5B file and both 7B shards together outside the repository. The script checks each SHA256 before loading. Run from the repository root after the earlier studies, setting MODELS to that directory. Keep the logs private. Each inference command replaces its local log and aggregate model CSV. No model weights, per-case outputs or raw prompts are committed.

```sh
export OPENBLAS_NUM_THREADS=1
LOGDIR=$(mktemp -d)
python src/narrative.py --model 1.5B --weights "$MODELS/qwen2.5-1.5b-instruct-q4_k_m.gguf" --local-log "$LOGDIR/small"
python src/narrative.py --model 7B --weights "$MODELS/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf" --local-log "$LOGDIR/large"
python src/check_narrative.py --check --small-log "$LOGDIR/small" --large-log "$LOGDIR/large"
python src/format_audit.py --model 1.5B --log "$LOGDIR/small" --check
python src/format_audit.py --model 7B --log "$LOGDIR/large" --check
```

Without logs, running python src/check_narrative.py --check rebuilds the 20-split evidence checks only. Replaying logs checks decisions without regenerating text. Exact inference counts may vary across builds. The format audit is post hoc and never changes which outputs are accepted. It checks the first and last candidate before fallback. For records with six fields and unchanged labels and missingness, numerically equal decimal representations, including Unicode minus signs, can be marked format-only.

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

Full legacy preprocessing reconstruction, independent clinical cohorts, survey sensitivity across all cycles, formal post-calibration inference, validated monitoring thresholds, free-text evaluation on corrected inputs and independent clinician assessment remain outstanding. The original GPU scripts still depend on legacy logic. Do not use them with these results.
