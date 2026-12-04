# Arabic Pipeline

`arabic.ipynb` is a thin orchestrator over the CLI in `src/ara/cli.py`. The
pipeline is the monolingual Arabic arm of CLEF 2025 CheckThat! Task 1.

## Environment

Python 3.12 is required by the pinned stack:

```bash
python -m pip install -r requirements-ara.txt
```

The shared `requirements.txt` targets Python 3.10 and the English/German/Italian
pipelines. Do not install both files into one environment.

## Profiles

Set the profile in the notebook or from the environment:

```python
RUN_PROFILE = "full"
```

```bash
NOTEBOOK_PROFILE=smoke jupyter lab
```

| Profile | What runs | Approximate time |
|---|---|---:|
| `smoke` | audit + one MARBERTv2 fold for 1 epoch | 2–5 minutes |
| `full` | audit, baseline, three backbones, gated ablation, ensemble, report | 3–5 GPU hours |

The `full` profile skips any run whose `summary.json` already exists. Set
`OVERWRITE = True` to retrain.

## Flags

| Flag | Default | Meaning |
|---|---|---|
| `RUN_PROFILE` | `"full"` | `"smoke"` or `"full"` |
| `OVERWRITE` | `False` | Retrain completed runs |
| `RUN_TEST` | `False` | Score the official test split |
| `CONFIRM_TEST` | `""` | Must be `"YES"` with `RUN_TEST` |
| `ALLOW_TEST_RERUN` | `False` | Permit a second test evaluation |

The test split is scored once. The notebook refuses a second evaluation unless
`ALLOW_TEST_RERUN=True`.

## CLI

```bash
# 1. audit the splits and verify the frozen folds
python -m src.ara.cli audit

# 2. official SBERT + LR baseline (train-only; also stores grouped OOF)
python -m src.ara.cli baselines

# 3. one backbone (repeat for arabert and araelectra)
python -m src.ara.cli train \
  --config configs/ara/marbert.yaml --name e2_marbert_local \
  --predict-splits dev_test,test

# 4. gated ablation
python -m src.ara.cli train \
  --config configs/ara/gated_marbert.yaml --name e4_gated \
  --predict-splits dev_test,test

# 5. freeze the ensemble; dev-test only
python -m src.ara.cli final \
  --runs e2_marbert_local,e2_araelectra_local --score-dev-test

# 6. score test once, then publish
python -m src.ara.cli final \
  --runs e2_marbert_local,e2_araelectra_local --score-dev-test --score-test
python -m src.ara.cli report --reference a1_sbert
python -m src.ara.cli error-analysis
python scripts/export_outputs_ara.py
```

`--folds-to-run 0 --epochs 1` makes a one-fold smoke run.

## Artifacts

| Path | Contents |
|---|---|
| `artifacts/ara/baselines/` | official dev/dev-test/test metrics plus grouped OOF reference |
| `artifacts/ara/runs/<name>/` | per-fold OOF, dev-test/test predictions, summary, checkpoints |
| `artifacts/ara/ensemble/` | `ensemble.json`, weighted probabilities, submission |
| `artifacts/ara/reports/` | CV table, ablation table, error analysis |
| `outputs_arabic/` | published subset: summary, metrics, predictions, report |

`artifacts/` is gitignored. Only the small `outputs_arabic/` subset is committed.

## Data

The official splits live in `data/arabic/`. `data/arabic/folds.csv` is the frozen
`StratifiedGroupKFold` assignment (5 folds, 2,913 rows, 665 article groups).
`data/arabic/features/pos_ar.tsv` caches 17 Universal Dependencies POS rates for
all 5,733 rows. SHA-256 checksums are listed in `data/arabic/README.md` and
verified by the audit.

## Known limitations

- **Prior shift.** Test is 29.8% SUBJ, train/dev about 43.1%. The threshold
  calibrated on OOF (0.48) transfers poorly: test macro-F1 0.5516 at 0.48 versus
  0.5671 at 0.5. The frozen threshold is reported unchanged.
- **Broken prior-aware variant.** `prior_variant` estimates a SUBJ prior of 1.0
  and is reported in `ensemble.json`, not used.
- **One test read.** No seed averaging; the published test estimate is a single
  sample of 1,036 rows.
- **No gain from the lexical branch.** The gate stays near 0.12 and E4 scores
  below plain MARBERTv2.
- **Label noise.** Pairwise annotator kappa is 0.538, so part of the error is
  annotation ambiguity.
