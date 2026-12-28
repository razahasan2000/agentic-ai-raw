# Subgroup coverage and evidence fidelity in models of self-reported diabetes

**Raza Hasan and Salman Mahmood** · Equal contribution

This branch accompanies the revised IJMI manuscript and technical supplement S1–S21. It evaluates a computational reporting pipeline for prior self-reported diabetes diagnosis. The study did not evaluate clinical screening, treatment effects or clinician comprehension.

**[Download the analysis archive](IJMI_Analysis.zip)** · [Reproduction guide](REPRODUCE.md) · [Revision scripts and tables](revision) · [Editable architecture](IJMI_Framework.svg)

## What changed

We used 20 stratified development splits of NHANES 2017–2018. The four cycles included 23,517 adults. The separate BRFSS transfer experiment used age, BMI and recorded sex with the same 339,312 held-out respondents for all fits. The numbers below are unweighted means of per-fit coverage percentages. The target was 90%.

| Evaluation | Group | Mondrian | Guarded |
|---|---|---:|---:|
| Later NHANES, XGBoost | Overall | 91.31% | 92.21% |
| Later NHANES, XGBoost | Non-Hispanic Black | 87.93% | 88.28% |
| BRFSS, logistic | Overall | 89.82% | 91.39% |
| BRFSS, logistic | Non-Hispanic Black | 86.59% | 86.84% |

At the default bandwidth, the estimated between-group variance was zero for all 20 XGBoost fits. Each fit therefore used its own pooled centre as a lower bound on the group cutoffs. Overall coverage improved while some groups remained below target.

## Check the results

From the repository root with Python 3.12 and the dependencies in [the guide](REPRODUCE.md), run these commands before regenerating files.

```sh
python revision/check_release.py
python src/prompt_study.py
python revision/summarize.py
```

The first command checks the archive and key manuscript numbers. The second replays 48 saved synthetic outputs. The third regenerates summary tables and Figure 3. For full reanalysis use the raw inputs and optional model weights described in the guide. Overlapping fits reuse participants. The split SD measures variation across fits.

| Supplement | Evidence |
|---|---|
| S1–S16 | [NHANES methods](IJMI.md), [earlier split 0 transport](TRANSPORT.md), [stress tests](COMPUTATIONAL.md) |
| S17 | [Endpoint exclusions](revision/excluded_summary.csv) and [BRFSS sensitivity](revision/no_border_transfer.csv) |
| S18 | [Cutoffs and bandwidth sensitivity](revision/guard.csv) |
| S19 | [20-fit transfer](revision/transfer_summary.csv), [subgroup coverage](revision/transfer_groups_summary.csv), [split 0 calibration](revision/calibration.png) |
| S20 | [Masking and imputation](revision/condition_summary.csv), [solver outcomes](revision/stress_simulations_summary.csv) |
| S21 | [Precision](revision/precision.csv), [adaptive display](revision/repair.csv), [7B replication](revision/replication.csv) |

At three decimals 428 of 717 internal simulations failed a score or radius check. Adaptive precision retained 666 and withheld 51. The fresh 7B diagnostic included 37 first attempts and six retries. The archived 37 retries belong to the original run. The stored counts cannot identify which field was omitted.

## Version history

Earlier paper files and the composite endpoint using HbA1c are historical. Use the self-report analysis above for the revised study. The split 0 BRFSS estimates in the original transport notes apply to Figure 3 and S6. Use S19 for the primary transfer results. The analysis archive contains aggregate results, scripts and synthetic responses. It excludes private inference logs, participant files and model weights.
