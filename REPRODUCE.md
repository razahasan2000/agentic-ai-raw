# Current IJMI release

Use Python 3.12 with NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0, xgboost-cpu 3.5.0, LightGBM 4.7.0, pyreadstat 1.3.9 and matplotlib 3.10.8. Optional local inference uses llama-cpp-python 0.3.38. Run python revision/check_release.py from a clean branch checkout before regenerating results. This additional repository check reads IJMI_Analysis.zip. Figure 2 and Figure S1 are available inside that archive.

# IJMI research files

This archive accompanies the manuscript and technical supplement S1-S21. Figure 1 is also an editable SVG. Figure 2 is results/coverage.pdf, Figure 3 is revision/calibration.png and Figure 4 is results/stress_plot.pdf. The older transport_plot script and the historical notes concern the single-fit analysis. Use the manuscript and S19 for the repeated analysis.

## Reproducing the revision

Work on an extracted copy. Scripts write results into revision/. Python and package versions appear in S16. The base research branch is https://github.com/razahasan2000/agentic-ai-raw/tree/ijmi/internal-replication-20-seeds. For the earlier coding audit and legacy traces, consult that branch. Individual records, private logs, weights and raw survey files are excluded here.

1. To reproduce descriptive summaries and the calibration figure from included tables, run the first three commands below. The fourth command checks the stored synthetic responses.
2. For raw-data reanalysis set CACHE to a directory with DEMO, BMX and DIQ files for H, I, J and L named e.g. DEMO_J.xpt. See https://wwwn.cdc.gov/nchs/nhanes/ and src/temporal.py. Set BRFSS to the decompressed 2023 LLCP XPT file as described in TRANSPORT.md. Paths below are examples.
3. For optional local inference set MODELS to a directory containing the two Qwen2.5 7B Instruct Q4_K_M GGUF shards, with lowercase 7b in their filenames. Hash checks are mandatory in the script. The replication file is written incrementally. Verify 37 initial and six retry cases after completion.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/src"
python revision/summarize.py
python src/prompt_study.py
export CACHE=/path/to/nhanes
export BRFSS=/path/to/LLCP2023.XPT
python revision/diagnostics.py
python revision/survey.py
python revision/no_border.py
python revision/summarize.py
export MODELS=/path/to/weights
python revision/replicate.py
```

## Data dictionary

The results folder contains original aggregate results and synthetic trial data. The revision folder contains new analyses. In the summary CSVs, mean, std and count refer to the arithmetic mean, sample SD and available split count. Zero denominators are omitted. Coverage, bias and probabilities use fractions unless a variable explicitly identifies percentage points. Group codes follow RIDRETH3 with -1 for overall, 0 for unclassified BRFSS and 1 for combined Hispanic in transfer only. M denotes the original cutoff and G the guard. See S17–S21 for variable definitions. no_border files retain original BRFSS partition membership after exclusion. In repair.csv, digits = 0 means withhold. In replication.csv, example = 1 marks the extra retry calls.
