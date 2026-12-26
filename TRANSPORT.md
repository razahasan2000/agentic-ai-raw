# Transfer between surveys

This extension tests a new age, BMI and recorded-sex logistic classifier with NHANES 2017–18 seed 0. It does not externally validate the full five-variable models. The endpoint is a self-reported prior diagnosis. The analysis is exploratory. No patient care or clinician assessment occurred.

## Run from the repository root

Use the Python 3.12 environment in IJMI.md plus pyreadstat 1.3.9 and matplotlib 3.10.8. Download the [CDC 2023 LLCP XPT archive](https://www.cdc.gov/brfss/annual_data/2023/files/LLCP2023XPT.zip). The uncompressed file requires 1.21 GB. See the [CDC codebook and coverage notes](https://www.cdc.gov/brfss/annual_data/annual_2023.html). Use an empty private cache outside the repository.

```sh
CACHE=$(mktemp -d)
curl -fLsS https://www.cdc.gov/brfss/annual_data/2023/files/LLCP2023XPT.zip -o "$CACHE/data.zip"
unzip -p "$CACHE/data.zip" > "$CACHE/llcp.xpt"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python src/transport.py --cache "$CACHE" --xpt "$CACHE/llcp.xpt" --check
python src/transport_plot.py
```

Omit --check to regenerate the six transport CSV files. The script checks the uncompressed XPT digest, outcome count, PSU uniqueness, disjoint subsets, set membership and inclusion, two weighted AUC identities, unchanged ranking after recalibration and 60 historical AUROCs. NHANES inputs are downloaded automatically if absent. Source hashes are in results/transport_inputs.txt.

## What changed

Use states and DC where available (Kentucky and Pennsylvania absent). Exclude territories and DIABETE4 unknown/refused. Response 1 is positive, 2 (pregnancy only), 3 and 4 are negative. Age uses _AGE80, BMI uses _BMI5 divided by 100 and sex uses _SEX. NHANES uses measured BMI, BRFSS uses reported height and weight. Missing BMI maps to zero after the training-reference transformation. The NHANES scaling and logistic probability map are frozen. Reserve the first fifth of a NumPy generator permutation (2023) for unweighted logistic recalibration on log odds. Only the other four fifths contribute BRFSS metrics. Recalibration does not update prediction sets.

Group identifiers use RIDRETH3 with both Hispanic codes merged into 1. Map BRFSS _RACE 8 to Hispanic, 1 to White (3), 2 to Black (4), 4 to Asian (6), 3/5/6/7 to residual (7), and missing/unknown to 0 (pooled cutoff). All named non-Hispanic groups use survey categories. The residual group is heterogeneous. Group −1 is overall. Thresholds are newly calibrated on five NHANES groups. Groups do not enter the probability model.

## Results

Frozen scores on 339,312 held-out responses had AUROC 0.7274, average precision 0.2474 and Brier score 0.11674. Recalibration reduced Brier to 0.11225 with unchanged ranking. Weighted performance differed. In particular the recalibrated slope was 1.2003 with survey weights versus 1.0136 unweighted. The guard increased overall unweighted coverage from 90.46% to 92.28%. Only the White group gained. Black group coverage stayed at 87.50%.

![Calibration and illustrative net benefit](results/transport_plot.png)

The last frozen bin has only 46 respondents. Bins span 0.10 each. Decision cutoffs do not represent tested actions. The all column in transport_decision.csv gives the flag-everyone comparator. The scores file reports average precision (ap), joint logistic calibration intercept and slope, and weighted/unweighted metrics. LR, XGB and LGBM rows with numerical suffixes are the original five-input later NHANES fits. J and L are the three-input model.

For weighted frozen intervals, use _LLCPWT and linearized weighted means or tied-rank AUROC contributions within state and _STSTR, one record per state–PSU pair. Give excluded domain records zero influence. Sum within-stratum sample variances multiplied by stratum size, centering 98 singleton contributions at zero. Use normal 95% intervals conditional on fixed models. These exploratory estimates exclude development uncertainty and do not establish national representativeness.
