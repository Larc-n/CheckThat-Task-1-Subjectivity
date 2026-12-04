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
| `full` | audit, baseline, three backbones, gated/sentiment ablations, loss ablation, ensemble, report | 3–5 GPU hours |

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

The final E6 test split is scored once. E3–E5 get one frozen scoring pass each
through `scripts/score_e_ara.py`; no model or threshold selection uses test. The
notebook refuses a second E6 evaluation unless `ALLOW_TEST_RERUN=True`.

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

# 4. gated lexical ablation (E2)
python -m src.ara.cli train \
  --config configs/ara/gated_marbert.yaml --name e4_gated \
  --predict-splits dev_test,test

# 5. sentiment (E3) and loss (E4, E5) ablations
python -m src.ara.cli train \
  --config configs/ara/e3_sent.yaml --name e3_sent \
  --predict-splits dev_test,test
python -m src.ara.cli train \
  --config configs/ara/e4_wce.yaml --name e4_wce \
  --predict-splits dev_test,test
python -m src.ara.cli train \
  --config configs/ara/e5_focal.yaml --name e5_focal \
  --predict-splits dev_test,test

# 6. freeze the ensemble; dev-test only
python -m src.ara.cli final \
  --runs e2_marbert_local,e2_araelectra_local --score-dev-test

# 7. score test once, then publish
python -m src.ara.cli final \
  --runs e2_marbert_local,e2_araelectra_local --score-dev-test --score-test
python -m src.ara.cli report --reference a1_sbert
python scripts/score_e_ara.py
python -m src.ara.cli error-analysis
python scripts/export_outputs_ara.py
```

`--folds-to-run 0 --epochs 1` makes a one-fold smoke run.

## Kaggle

`scripts/kaggle_ara_e/` contains the one-session E3–E5 kernel. Kaggle mounts the
private dataset contents directly; `run.py` locates `src/ara` and copies the repo
to `/kaggle/working/repo`. Build the bundle, upload the private dataset, then push
the kernel:

```bash
python scripts/kaggle_ara_e/build_bundle.py --out /tmp/ara_e/ara_e_bundle.zip
kaggle datasets create -p /tmp/ara_e/dataset -r zip
kaggle kernels push -p /tmp/ara_e/kernel -t 10800 --accelerator NvidiaTeslaT4
kaggle kernels logs danarfthr/checkthat-arabic-e -f
kaggle kernels output danarfthr/checkthat-arabic-e -p /tmp/ara_e/out -o
```

The kernel runs a one-fold smoke gate before the full E3/E4/E5 runs. Training
outputs go to `/kaggle/temp/ara`; only OOF files, split predictions, summaries,
histories, and the sentiment cache are written to `/kaggle/working/results`.

## Artifacts

| Path | Contents |
|---|---|
| `artifacts/ara/baselines/` | official dev/dev-test/test metrics, grouped OOF reference, split probabilities |
| `artifacts/ara/runs/<name>/` | per-fold OOF, dev-test/test predictions, summary, checkpoints |
| `artifacts/ara/features/sentiment/` | frozen CAMeL sentiment features for E3 |
| `artifacts/ara/ensemble/` | `ensemble.json`, weighted probabilities, submission |
| `artifacts/ara/reports/` | CV table, ablation table, error analysis |
| `outputs_arabic/` | published subset: summary, E3–E5 metrics/comparisons, predictions, report |

`artifacts/` is gitignored. Only the small `outputs_arabic/` subset is committed.

## Data

The official splits live in `data/arabic/`. `data/arabic/folds.csv` is the frozen
`StratifiedGroupKFold` assignment (5 folds, 2,913 rows, 665 article groups).
`data/arabic/features/pos_ar.tsv` caches 17 Universal Dependencies POS rates for
all 5,733 rows. `data/arabic/features/sentiment/` caches the frozen CAMeL
sentiment features used by E3. SHA-256 checksums for the raw splits are listed
in `data/arabic/README.md` and verified by the audit.

## Known limitations

- **Prior shift.** Test is 29.8% SUBJ, train/dev about 43.1%. The threshold
  calibrated on OOF (0.48) transfers poorly: test macro-F1 0.5516 at 0.48 versus
  0.5671 at 0.5. The frozen threshold is reported unchanged.
- **Broken prior-aware variant.** `prior_variant` estimates a SUBJ prior of 1.0
  and is reported in `ensemble.json`, not used.
- **Frozen test reads.** The final ensemble is read once; E3–E5 get one frozen
  scoring pass each for the ablation table. No threshold or model selection
  uses test. No seed averaging.
- **No gain from the lexical branch.** The gate stays near 0.12 and E2 scores
  below plain MARBERTv2.
- **No gain from sentiment or focal.** E3 versus E4 is +0.0048 OOF (p=0.625);
  E5 versus E4 is +0.0009 OOF (p=0.924). Both are reported as negative results.
- **Label noise.** Pairwise annotator kappa is 0.538, so part of the error is
  annotation ambiguity.
