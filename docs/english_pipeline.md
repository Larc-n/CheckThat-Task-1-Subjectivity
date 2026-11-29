# English Pipeline Notebook

`english.ipynb` is a thin orchestrator over the existing CLI in
`src/eng/cli.py`. It runs on the **global Python interpreter** and does not
create or activate a `.venv`.

## Kernel

The notebook expects the kernel **Python (global CUDA)**. It is registered with:

```powershell
py -3.10 -m ipykernel install --user --name english-global --display-name "Python (global CUDA)"
```

Launch Jupyter from the repository root:

```powershell
cd "<path-to-repo>\CheckThat-Task-1-Subjectivity"
py -3.10 -m jupyter lab
```

Select **Python (global CUDA)** in the kernel picker.

## Profiles

| Profile | What runs | Approximate time |
|---|---|---:|
| `smoke` | audit + one 1-epoch I1 run | 2–4 minutes |
| `full` | all stages, seed 42 screening + 5-seed final | ±1.5 hours (measured 94 minutes) |
| `full` + `STRICT_5SEED=True` | all backbone/ablation seeds + G2 on every backbone | 6–9 hours |

Set the profile in the notebook:

```python
RUN_PROFILE = "full"
```

Or from PowerShell before launching Jupyter:

```powershell
$env:NOTEBOOK_PROFILE="smoke"
```

If `NOTEBOOK_PROFILE` is set in the environment, it overrides the visible
variable. Remove it (`Remove-Item Env:NOTEBOOK_PROFILE`) or restart Jupyter to
return to `full`.

## Important flags

| Flag | Default | Meaning |
|---|---|---|
| `RUN_PROFILE` | `"full"` | `"smoke"` or `"full"` |
| `STRICT_5SEED` | `False` | Run stage 1/ablation with all 5 seeds and G2 on every backbone |
| `FINAL_EPOCHS` | `6` | Fixed epochs for the final five-seed fit (CV median best epoch) |
| `RETRAIN_FINAL` | `False` | Force retraining of the five final seed runs |
| `RUN_TEST` | `False` | Run the official test evaluation |
| `CONFIRM_TEST` | `""` | Must be `"YES"` together with `RUN_TEST=True` |
| `ALLOW_TEST_RERUN` | `False` | Permit a second test evaluation when `metrics_test.json` exists |
| `OVERWRITE` | `False` | Re-run every completed stage instead of skipping it |
| `HF_OFFLINE` | `True` | Use cached/local models only; set `False` if a model is missing |

## Retrain only the final five seeds

`OVERWRITE=True` is destructive: it retrains backbones, ablations, CV and final
runs (±1.5 hours). The final seeds are retrained automatically when
`FINAL_EPOCHS` differs from the epoch count stored in their `summary.json`:

```python
FINAL_EPOCHS = 6   # current value: 6 = CV median best epoch
OVERWRITE = False
```

The final cell reads the stored epoch count, removes only
`artifacts/eng/runs/final_modernbert_best_s*`, and retrains them. The operation
is idempotent: once the five runs store 6 epochs, rerunning the cell skips
them. Set `RETRAIN_FINAL = True` to force a retrain without changing the epoch
count.

Then run the config cell, the helper cell, the CV cell (it skips), the final
seed cell, the dev-test ensemble cell, and optionally the test cell.

## Test guard

The official test split has been evaluated for two frozen variants: the 3-epoch
model (`tau = 0.59`, macro-F1 0.7602) and the final 6-epoch model (macro-F1
0.7396). The 6-epoch model is the reported system; the 3-epoch metrics and
predictions are kept in `artifacts/eng/final/archive_3epoch_test/`. The notebook
skips test by default. To run it deliberately:

```python
RUN_TEST = True
CONFIRM_TEST = "YES"
ALLOW_TEST_RERUN = True   # required because metrics_test.json already exists
```

Cell 26 also checks the file on disk and forces `RUN_TEST=False` when
`ALLOW_TEST_RERUN` is not set. Do not select seeds, thresholds, or
configurations from test results. The threshold comes from the 5-fold
out-of-fold CV (`tau_median`).

## Memory

The laptop has 6 GB VRAM and about 12 GB RAM. Before a long run, close Chrome,
Edge, Discord, and other GPU-heavy applications; keep the Jupyter or VS Code
window that hosts the kernel open. The setup cell prints available physical RAM
and warns below 2.5 GB.

If a training subprocess fails with:

```text
DLL load failed ... The paging file is too small
```

close other applications (keep Jupyter/VS Code open) and rerun the cell. The
official scorer starts a second Python process, so low free RAM can make that
subprocess fail even when training itself succeeded.

If a cell fails with:

```text
UnicodeEncodeError: 'charmap' codec can't encode character '\u258a'
```

the child process is using the Windows cp1252 console encoding for a Unicode
progress bar. The notebook sets `PYTHONIOENCODING=utf-8` and `PYTHONUTF8=1` in
the `run()` helper. If you use an older copy of the notebook, add those two
lines to the `run()` environment block and rerun the helper cell.

## Outputs

`artifacts/` is machine-local and gitignored; `outputs_english/` is the small
published subset produced by `python scripts/export_outputs.py`.

| Artifact | Path | Published |
|---|---|---|
| Audit table | `reports/eng/audit.md` | no |
| Baseline metrics | `artifacts/eng/baseline/` | no |
| Backbone/ablation runs | `artifacts/eng/runs/` | no |
| CV results | `artifacts/eng/runs/cv_modernbert_best_s42/cv_results.json` | no |
| Final ensemble | `artifacts/eng/final/final_modernbert_best_test/` | no |
| Official submission | `outputs_english/preds/task1_mono_english.tsv` | yes |
| Submission ZIP | `outputs_english/task1_mono_english.zip` | no (local only) |
| Summary table | `outputs_english/summary_results.csv` | yes |
| Ablation table | `outputs_english/ablation_results.csv` | yes |
| Per-seed results | `outputs_english/seed_results.csv` | yes |
| Final metrics | `outputs_english/metrics/` | yes |
| Full report | `reports/eng/results.md` | no |
| Error analysis | `reports/eng/error_analysis_test.md` | no |
| Reliability | `reports/eng/reliability_test.md` | no |
| Notebook logs | `artifacts/eng/notebook_logs/` | no |

`reports/eng/` and `outputs_english/task1_mono_english.zip` are excluded through
`.git/info/exclude`, so they stay on disk without being pushed.

The submission file keeps the header `sentence_id<TAB>label`. The official
scorer requires that header; the proposal's "no header" sentence is not
compatible with this scorer version.
