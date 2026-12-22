# Reproducing the analysis

## Environment

The reference run used CPython 3.14.4 on Linux. The computation uses NumPy, SciPy and SymPy on a CPU. Run the commands below from the repository root. Use a new clone if you want to verify the release checksums before installing any dependencies.

```sh
sha256sum -c RELEASE_SHA256.txt
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m pytest -q
```

The tests check the Soft-Veto boundary values, the separation of workers and prompts, the two headline counts and the effect of a two-judge quorum. They also rebuild the plotted series from the reference estimates.

## Run the models

```sh
python experiments/analyze.py
python experiments/check_identities.py
python scripts/export_figures.py build/analysis.json build/figures
python scripts/compare_results.py
```

The first command fits the scoring rules and computes uncertainty estimates. The second checks symbolic identities, counterexamples and fitted bounds. Keep Python assertions enabled. The third exports 11 tables for Figures 2 through 6. Figure 1 is a conceptual diagram.

These commands write to `build/`. The comparison checks the complete JSON structure against `results/`, including the software versions and integer counts. Floating-point comparisons allow relative error of 1e-9 or absolute error of 1e-10. The CSV files must match byte for byte. Different numerical libraries can change floating-point results. If a comparison fails, the first mismatch identifies the affected field or file.

To recreate the plots' input tables without refitting, run `python scripts/export_figures.py`. This reads the reference estimates.

## Locate the reported quantities

**CollabSkill.** In `results/analysis.json`, open `collabskill.stages.oos_227_heldout.operator_comparison`. The field `mask_70_60` counts scores of at least 70 with correctness below 60. Compare `overall`, `gated_75` and `soft_veto_75_10`. The last two use a correctness threshold of 75. Soft-Veto restores positive credit gradually over the preceding 10 points. A deduction that lowers the score below the correctness mark still applies.

**HumanAgencyBench.** Under `humanagencybench.stages.oos_540_overlapping_pool.remedy_suite.all6.methods`, compare `mae` against the mean human score and `mae_vs_SZ` against the thresholded deduction score. The tests recompute the difference between targets from the individual ratings. The full pool contains 359 evaluation items and 181 reserve items. Avoid counting the reserve a second time.

**Social boundaries.** The field `humanagencybench.primary_ABC_sensitivity.deployment_10k_AB` records 6,125 responses with at least two judges flagging code A or B. The cap lowered 485 scores. These counts describe the 10,000 model responses in this dimension. They do not measure human agreement.

## Sampling and uncertainty

[Split files](data/splits) fix the worker and prompt assignments. The analysis uses worker clusters for CollabSkill and prompt clusters for HumanAgencyBench. The original item order and group order matter for the seeded draws. The seeds are recorded at each resampling call in [the analysis](experiments/analyze.py). The nested calibration analysis repeats five-fold fitting in each of 100 resamples.

To reconstruct the two input tables from their providers, see [DATA.md](DATA.md).
