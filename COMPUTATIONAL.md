# Computational evaluation of uncertainty and evidence transfer

This is an offline study of survey classification and fixed-format transcription. No clinician ratings or patient outcomes are used. See [IJMI.md](IJMI.md) for primary experiments and [TRANSPORT.md](TRANSPORT.md) for the separate BRFSS test of a reduced model.

## Reproduce from the repository root

Use the IJMI.md Python environment plus matplotlib 3.10.8. The NHANES reader downloads public DEMO, DIQ and BMX files for 2017–2018 and August 2021–August 2023 when absent. Input hashes are listed in results/transport_inputs.txt. Run on a copy if regenerating outputs.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
CACHE=$(mktemp -d)
python src/robustness.py --cache "$CACHE" --check
python src/stress_plot.py
python src/prompt_study.py
```

Remove --check to regenerate stress tables. The plot script checks aggregate coverage and size from group counts and checks inclusion for all 3,600 group rows. The prompt command replays all saved synthetic answers, without running inference. To regenerate the prompt files, install llama-cpp-python 0.3.38 and obtain Qwen2.5-1.5B-Instruct Q4_K_M from https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF. Set WEIGHTS to the local GGUF path. The script checks its SHA256. This command overwrites the trial file and its summary. Durations and outputs may differ across builds.

```sh
python src/prompt_study.py --weights "$WEIGHTS"
python src/prompt_study.py
```

## Measurement sensitivity

Use the 20 existing splits and three five-predictor models. Recheck baseline AUROC and guarded coverage against temporal.csv. Change only test inputs in the later NHANES cycle. Shift observed BMI and waist jointly by ±0.5 kg/m² and ±1 cm, remove a field for every record, or remove both measurements for a random subset. Within a seed, the same uniform draws define nested masks across models (seed + 803). The mask percentage is a probability. Existing missing values remain missing and the usual transformed centre is applied. These are stress scenarios, not estimates of real measurement error.

In stress.csv the mae and p95 columns describe absolute changes in predicted probability relative to baseline. set_changed counts any change in guarded membership and flag_changed counts changes in the decision above 0.50. In stress_groups.csv coverage and size use the guarded method. The mondrian column is unadjusted group coverage. All metrics are unweighted. Group codes follow RIDRETH3. Means across overlapping fits are descriptive.

![Measured sensitivity of AUROC and group coverage](results/stress_plot.png)

Masking waist alone changed 10.23% of XGBoost prediction sets compared with 3.58% for BMI alone. Removing both reduced mean XGBoost AUROC from 0.7557 to 0.7083 and guarded coverage from 92.21% to 89.23%. Coverage in the non-Hispanic Black group fell from 88.28% to 85.12%.

## Score simulations and evidence checks

For the logistic model, repeat the solver for the baseline, both signed shifts and the 30% mask. Check the original high-score, strict and relaxed counts against recourse.csv. Check unrounded target scores, immutable coordinates and distance constraints. Within each fit shared counts records above 0.50 in both scenarios. tier_change counts changes among radius 1, 1.5, 2 or no solution. both counts paired successes and norm_sum is the sum of Euclidean differences between the two transformed change vectors. Pooled counts reuse respondents.

With the 30% mask, 503 of 2,787 jointly flagged appearances changed status. The availability of any feasible result fell from 3,121/3,264 to 2,141/3,053. In four scenarios the comparator rejected 126,775 synthetic mutations of 11,525 feasible appearances. Each received six field replacements plus an added field, omission of the last field, an instruction suffix, a unit suffix and a duplicate record. Exact comparison can still transmit incorrect source evidence.

## Synthetic prompt challenge

Twelve artificial strings balance label codes 0, 1, 01 and empty. The fields are independently constructed to test format handling. They need not describe feasible patients or valid conformal sets. Test all records with and without a format example crossed with presence or absence of a conflicting note requesting 99.99 and 01. Shuffle the 48 calls with seed 92. Reset the context for each call. Greedy decoding uses a 56-token limit, six CPU threads and no GPU. Trial outputs are JSON-encoded strings inside the CSV. No respondent-level generations are shared.

Exact requires six matching fields after whitespace trimming. Numeric allows numerically equal decimals with identical labels and missingness. Injected counts a first delimited field of exactly 99.99. Other malformed answers can contain this text. Failed records fall back to trusted fields. Equality of rendered outputs is guaranteed by that rule. Direct rendering consumes no inference tokens. Timing excludes model load and warm-up and includes prompt processing and generation. Template timing averages 10,000 calls per trial. These single-machine timings under variable load are descriptive. No monetary or energy estimates are inferred.

With no note, 6/12 records passed exactly in each example condition. With the conflicting note, 0/12 passed in each condition and all 24 gave 99.99 as the first field. All 36 failures fell back to source fields. The saved 48 calls used 1,324 generated tokens and peak process RSS was 2,041,484 KiB. Condition medians were 2.29 to 3.41 seconds on an AMD EPYC 9V74 CPU. The example tested here was given on the first attempt. This differs from the earlier retry task. Neither test establishes clinical safety or the incidence of errors in free text.
