# CLEF 2025 CheckThat! Task 1 — Subjectivity in News Articles

Course project for **Deep Learning**, Department of Computer Science and
Electronics, Universitas Gadjah Mada (2026).

The task is binary sentence-level classification: decide whether a sentence from
a news article expresses the author's subjective stance (**SUBJ**) or reports the
covered topic objectively (**OBJ**). The official ranking metric is macro-F1.

This repository contains the **monolingual English**, **German**, **Bulgarian**,
**Italian**, and **Arabic** pipelines.

---

## Results

### English (monolingual)

Final system: five-seed probability ensemble of ModernBERT-base with a
3-dimensional frozen FinBERT sentiment channel, gated fusion (projection 16,
gate bias −2), and focal loss (γ = 2). Trained on `train + dev` for 6 epochs;
decision threshold τ = 0.59 from 5-fold out-of-fold calibration on `train + dev`.

| Split | Macro-F1 | SUBJ-F1 | Accuracy |
|---|---:|---:|---:|
| `dev-test` (484) | 0.7454 | 0.5980 | 0.8306 |
| `test` (300) | **0.7396** | 0.6458 | 0.7733 |

Against the official baseline (SBERT + Logistic Regression) on `test`:
macro-F1 0.5370 → 0.7396, a paired-bootstrap gain of **+0.2025**
(95% CI [0.1332, 0.2699], p = 0.0010, 2,000 resamples).

Backbone comparison under a common architecture (single seed, dev-test):

| ID | Encoder | Dev Macro-F1 | Dev-test Macro-F1 |
|---|---|---:|---:|
| I0 | SBERT + Logistic Regression (baseline) | 0.7271 | 0.6329 |
| I0b | TF-IDF 1–2 gram + Linear SVM | 0.5990 | 0.5583 |
| I1 | ModernBERT-base | 0.7294 | 0.7094 |
| I2 | mDeBERTa-v3-base | 0.7726 | **0.7294** |
| I3 | DeBERTa-v3-base | **0.7986** | 0.7119 |
| I4 | XLM-RoBERTa-base | 0.7387 | 0.6863 |
| I5 | XLM-RoBERTa-large | 0.8081 | 0.7232 |
| I6 | NeoBERT | 0.6905 | 0.6576 |

Full tables, the component ablation, per-seed results, and the metric JSON are
in [`outputs_english/`](outputs_english/).

### German (monolingual)

Final system (`G8`): `GElectra-large` fused with a 3-dimensional frozen German
news sentiment vector (`mdraw/german-news-sentiment-bert`: polarity, neutrality,
confidence; standardized on `train`) through a learnable sigmoid gate
(projection 64, gate bias init `−2.0`), fine-tuned with class-weighted
cross-entropy (`OBJ 0.8130`, `SUBJ 1.2987`) and calibrated on `dev_de`
(`T* = 0.12`).

| Kode | System | T* | Dev Macro-F1 | Dev-Test Macro-F1 | Test Macro-F1 | Test SUBJ-F1 | Test Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| `Baseline` | SBERT + Logistic Regression | - | 0.6678 | 0.7048 | 0.6879 | 0.6070 | 0.7089 |
| `G0` | `mDeBERTa-v3-base` | 0.44 | 0.7860 | 0.8425 | 0.7881 | 0.7117 | 0.8156 |
| `G1` | `GBERT-large` | 0.77 | 0.8145 | 0.8775 | 0.8012 | 0.7336 | 0.8242 |
| `G2` | `GottBERT-base` | 0.15 | 0.7948 | 0.8277 | 0.8013 | 0.7297 | 0.8271 |
| `G3` | `GElectra-large` (Weighted CE) | 0.65 | 0.8221 | 0.8650 | 0.8408 | 0.7793 | 0.8646 |
| `G4` | `GeBERTa-base` | 0.54 | 0.8105 | 0.8232 | 0.7876 | 0.6995 | 0.8242 |
| `G5` | Ensemble (`G1 + G2 + G3`) | 0.34 | **0.8240** | 0.8761 | 0.8265 | 0.7665 | 0.8473 |
| `G6` | Ensemble (`G1 + G2 + G3 + G4`) | 0.43 | 0.8230 | 0.8661 | 0.8194 | 0.7523 | 0.8444 |
| `G7` | `GElectra-large` + Focal Loss (γ = 2) | 0.49 | 0.8072 | **0.8826** | 0.8302 | 0.7719 | 0.8501 |
| `G8` | `GElectra-large` + Sentiment (Weighted CE) | 0.12 | 0.8119 | 0.8805 | **0.8546** | **0.8069** | **0.8703** |
| `G9` | `GElectra-large` + Focal Loss + Sentiment | 0.48 | 0.8158 | 0.8822 | 0.8410 | 0.7838 | 0.8617 |

Ablation findings on `GElectra-large` (single seed `42`, `test` N = 347):
class-weighted cross-entropy outperforms focal loss (`G3 0.8408` vs `G7 0.8302`;
`G8 0.8546` vs `G9 0.8410`), while adding domain-matched German news sentiment
consistently improves both loss variants (`+0.0138` for `G8` over `G3`, lifting
`SUBJ-R` from `0.7034` to `0.7966`, and `+0.0108` for `G9` over `G7`) with
selective learned gates (`mean gate = 0.1223` on `test` for `G8`, `0.1201` for
`G9`). Full tables, probabilities, features, and predictions are in
[`outputs_german/`](outputs_german/); the pipeline is
[`german.ipynb`](german.ipynb).

### Italian (monolingual)

Offline teacher-student knowledge distillation (Gemini 3.8 Flash teacher with
prescriptive Italian subjectivity rules + 6-shot exemplars) into `BERTino`
(68M), `UmBERTo` (110M), and `XLM-RoBERTa-Large` (560M) using
`DualDistillationLoss` (Binary Focal Loss $\alpha=0.75, \gamma=2.0$ + KL
Divergence $\tau=2.0, \lambda=0.5$), followed by `dev_it` threshold calibration
and soft-voting ensembling.

| System | T* | Dev Macro-F1 | Dev-Test Macro-F1 | Test Macro-F1 | Test SUBJ-F1 | Test Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Majority Class (Always OBJ) | - | 0.4235 | 0.4236 | 0.3910 | 0.0000 | 0.6421 |
| BERTino (68M) | 0.65 | 0.7492 | 0.8074 | 0.7771 | 0.7182 | 0.7926 |
| UmBERTo (110M) | 0.42 | 0.7398 | 0.8359 | 0.7668 | 0.7130 | 0.7793 |
| XLM-RoBERTa-Large (560M) | 0.75 | 0.7603 | 0.8324 | 0.7864 | 0.7164 | 0.8094 |
| Dual Ensemble (0.60B + 0.40U) | 0.52 | 0.7620 | 0.8434 | **0.7930** | **0.7411** | **0.8060** |
| Tri-Backbone Ensemble (0.45B + 0.20U + 0.35X) | 0.71 | **0.7711** | 0.8184 | 0.7679 | 0.6872 | 0.7960 |

Full tables, probabilities, figures, and metric JSONs are in
[`outputs_italian/`](outputs_italian/); the post-LLM pipeline is
[`italian.ipynb`](italian.ipynb).

### Arabic (monolingual)

Final system (E6): soft vote of MARBERTv2 (weight 0.8) and AraELECTRA (weight 0.2),
both fine-tuned with class-weighted cross-entropy on `train + dev`. The decision
threshold 0.48 is the median of five nested out-of-fold thresholds, frozen before
the test labels were read.

| Split | Macro-F1 | SUBJ-F1 |
|---|---:|---:|
| OOF (2,913) | 0.5751 | 0.5229 |
| `dev-test` (748) | 0.5350 | 0.4697 |
| `test` (1,036) | **0.5516** (0.5671 at t=0.5) | 0.4781 |

E-series comparison on dev-test (t=0.5); OOF is grouped 5-fold:

| ID | Encoder | OOF Macro-F1 | Dev-test Macro-F1 |
|---|---|---:|---:|
| E0 | SBERT + Logistic Regression | — | 0.5306 |
| E1a | MARBERTv2 | **0.5674** | 0.5269 |
| E1b | AraBERTv2 | 0.5553 | 0.5421 |
| E1c | AraELECTRA | 0.5469 | 0.5525 |
| E2 | MARBERTv2 + gated TF-IDF/POS/cue branch | 0.5565 | 0.5301 |
| E3 | MARBERTv2 + 3D sentiment concat | 0.5667 | 0.5281 |
| E4 | MARBERTv2 + class-weighted CE (no smoothing) | 0.5618 | 0.5349 |
| E5 | MARBERTv2 + focal loss (γ=2) | 0.5596 | 0.5213 |

The ensemble beats MARBERTv2 alone in all five folds (mean +0.0193; paired
bootstrap 95% CI [0.0042, 0.0276], p = 0.005; McNemar p = 0.001). The official
baseline (SBERT + LR, train only, t=0.5) scores 0.5027 on dev, 0.5306 on
dev-test, and 0.5045 on test. On test, E6 reaches 0.5516 at its frozen threshold;
the paired gain over E0 is +0.0473 (95% CI [0.0079, 0.0869], p = 0.013).

E2, E3, and E5 are negative or flat results. The gate stays near 0.12 and E2
scores 0.5565 OOF, below plain MARBERTv2. E3 sentiment adds only +0.0048 OOF
over E4 (p = 0.625) and changes sign on dev-test. E5 focal is +0.0009 OOF over
E4 (p = 0.924). Full tables, metrics, and predictions are in
[`outputs_arabic/`](outputs_arabic/).

---

## Repository layout

```text
.
├── README.md                  # this file
├── requirements.txt           # pinned dependencies (Python 3.10)
├── requirements-ara.txt       # Arabic pipeline pins (Python 3.12)
│
├── english.ipynb              # English pipeline orchestrator
├── german.ipynb               # German pipeline orchestrator
├── bulgarian.ipynb            # Bulgarian pipeline orchestrator
├── italian.ipynb              # Italian post-LLM pipeline orchestrator
├── arabic.ipynb               # Arabic pipeline orchestrator
├── docs/english_pipeline.md   # English notebook: profiles, flags, troubleshooting
├── docs/arabic_pipeline.md    # Arabic notebook: profiles, CLI, artifacts
│
├── src/eng/                   # English pipeline modules
│   ├── cli.py                 # audit / features / train / eval / cv / final / bootstrap / report
│   ├── data.py, preprocess.py # loading and minimal sanitisation
│   ├── modeling.py            # encoder + sentiment fusion head
│   ├── sentiment.py           # frozen FinBERT feature extraction
│   ├── losses.py              # weighted CE and focal loss
│   ├── train.py               # fine-tuning loop
│   ├── calibrate.py, cv.py    # threshold search, 5-fold OOF calibration
│   ├── evaluate.py, metrics.py# official metrics, ECE, Brier
│   ├── bootstrap.py           # paired bootstrap significance test
│   └── report.py              # markdown report generation
├── src/ita/                   # Italian offline LLM teacher distillation scripts
│   ├── teacher_prompt.py      # 14 prescriptive rules + 6-shot Italian prompt
│   └── distill_offline.py     # batched offline teacher distillation runner
├── src/ara/                   # Arabic pipeline modules
│   ├── cli.py                 # audit / baselines / train / final / report / error-analysis
│   ├── data.py                # TSV loading, SHA-256 audit, grouped folds
│   ├── features.py            # char TF-IDF, UD POS rates, stance cues
│   ├── train.py               # grouped 5-fold fine-tuning, gated/sentiment heads
│   ├── losses.py              # class-weighted CE and focal loss
│   ├── sentiment.py           # frozen Arabic sentiment features (E3)
│   ├── calibration.py         # nested threshold search and prior estimate
│   ├── ensemble.py            # simplex weights, soft voting, significance
│   ├── metrics.py             # macro-F1, bootstrap, McNemar
│   ├── baselines.py           # official SBERT + LR baseline and grouped OOF
│   └── report.py              # CV and ablation tables
├── configs/eng/               # base config, per-backbone and ablation configs
├── configs/ara/               # base config, backbones, gated/sentiment/loss variants
├── scripts/                   # ensemble, error analysis, export, Kaggle helpers
│   ├── score_e_ara.py         # E3–E5 metrics and paired comparisons
│   └── kaggle_ara_e/          # one-session Kaggle kernel for E3–E5
│
├── baseline/                  # organizer baseline (SBERT + Logistic Regression)
├── scorer/                    # organizer official scorer
├── data/                      # official CLEF 2025 Task 1 splits (+ italian/distillation/*.jsonl)
├── misc/                      # dataset statistics helper
│
├── outputs_english/           # published English results
│   ├── summary_results.csv    # backbones + final ensemble
│   ├── ablation_results.csv   # component ablation A–K
│   ├── seed_results.csv       # per-seed dev-test and test
│   ├── metrics/               # final metric JSON (paths relativised)
│   ├── preds/                 # submission + baseline + final predictions
│   ├── dev_test/              # per-model dev-test predictions
│   └── probs/                 # final test probabilities
├── outputs_arabic/            # published Arabic results
│   ├── summary_results.csv    # E0–E6 comparison table
│   ├── e_results.csv          # E3–E5 split metrics
│   ├── e_comparisons.csv      # paired comparisons for E3–E5
│   ├── ablation_results.csv   # CV table per experiment
│   ├── metrics/               # baseline, OOF, dev-test, and test metric JSON
│   ├── preds/                 # submission predictions
│   ├── dev_test/              # per-model dev-test predictions
│   ├── probs/                 # weighted ensemble probabilities
│   └── report.md              # course report (Indonesian)
├── outputs_german/            # published German results
│   ├── summary_results.csv    # Baseline and G0–G9 comparison table
│   ├── features/              # standardized 3D sentiment features and gate stats
│   ├── preds/                 # test TSV predictions (Baseline and G0–G9)
│   └── probs/                 # cached split probabilities (G0–G4, G7–G9)
├── outputs_bulgarian/         # published Bulgarian results
└── outputs_italian/           # published Italian results
```

`models/`, `artifacts/`, and `data/*/baseline_pred.tsv` are gitignored: they are
machine-local weights, run logs, and regenerable predictions.

---

## Setup

Python 3.10 with CUDA is assumed; a 6 GB GPU was used for all runs.

```powershell
python -m pip install -r requirements.txt
```

`models/` holds locally cached encoders. If it is missing, download them first:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/download_models.ps1
```

Set `HF_OFFLINE = False` in `english.ipynb` to let Hugging Face fetch a model
instead of reading from `models/`.

The Arabic pipeline uses its own Python 3.12 pins because the shared
`requirements.txt` targets Python 3.10:

```bash
python -m pip install -r requirements-ara.txt
```

---

## Reproducing the English pipeline

`english.ipynb` is a thin orchestrator over the CLI in `src/eng/cli.py`. Run it
from the repository root with the global interpreter — no virtual environment is
required. See [`docs/english_pipeline.md`](docs/english_pipeline.md) for the
profiles (`smoke` / `full`), the flag reference, and the low-memory notes.

The underlying commands, in order:

```powershell
# 1. data audit and frozen sentiment features
python -m src.eng.cli audit    --config configs/eng/base.yaml
python -m src.eng.cli features --config configs/eng/base.yaml

# 2. backbone screening (dev-test is the internal validation split)
python -m src.eng.cli train --config configs/eng/i2_mdeberta.yaml --name i2_mdeberta_s42 --seed 42 --eval-dev-test

# 3. 5-fold out-of-fold threshold calibration on train + dev
python -m src.eng.cli cv --config configs/eng/ablation/g2_sent3_gated_bg2.yaml --name cv_modernbert_best_s42 --seed 42

# 4. final fit, one run per seed
python -m src.eng.cli final --config configs/eng/ablation/g2_sent3_gated_bg2.yaml --name final_modernbert_best_s42 --seed 42 --epochs 6 --cv-run artifacts/eng/runs/cv_modernbert_best_s42

# 5. five-seed probability ensemble
python scripts/ensemble.py --runs (42..46 | ForEach-Object { "artifacts/eng/runs/final_modernbert_best_s$_" }) --split test --threshold 0.59 --output artifacts/eng/final/final_modernbert_best_test
```

Regenerate the published results after a run:

```powershell
python scripts/export_outputs.py
```

The `test` split is evaluated once, after the configuration and threshold are
frozen. `english.ipynb` blocks a second evaluation unless `ALLOW_TEST_RERUN` is
set explicitly.

---

## Reproducing the German pipeline

Open [`german.ipynb`](german.ipynb) and run all cells. It loads the four German
splits (`train_de`, `dev_de`, `dev_test_de`, `test_de_labeled`), applies minimal
quote/whitespace sanitization, audits tokenizer fertility, runs the SBERT + LR
baseline, extracts standardized 3D sentiment vectors offline via
`mdraw/german-news-sentiment-bert`, trains or loads cached split probabilities
for the five encoders (`G0`–`G4`) plus the `GElectra-large` loss/sentiment
ablations (`G7`–`G9`), calibrates thresholds on `dev_de`, builds ensembles
(`G5`, `G6`), exports `outputs_german/`, and verifies scores via
`scorer/evaluate.py`.

---

## Reproducing the Italian pipeline

Open [`italian.ipynb`](italian.ipynb) and run all cells (tested on Kaggle GPU).
Starting from the pre-distilled teacher datasets in
`data/italian/distillation/`, it verifies distillation parity, audits tokenizer
fertility, trains `BERTino`, `UmBERTo`, and `XLM-RoBERTa-Large` with
`DualDistillationLoss`, calibrates thresholds and ensemble weights on `dev_it`,
evaluates `dev_test_it` and `test_it_labeled`, exports `outputs_italian/`, and
runs `scorer/evaluate.py`.

---

## Reproducing the Arabic pipeline

`arabic.ipynb` is a thin orchestrator over the CLI in `src/ara/cli.py`. Run it
from the repository root with the Arabic environment. See
[`docs/arabic_pipeline.md`](docs/arabic_pipeline.md) for the profiles
(`smoke` / `full`), the flag reference, and the artifact table.

The underlying commands, in order:

```bash
# 1. data audit and frozen grouped folds
python -m src.ara.cli audit

# 2. official SBERT + LR baseline (train-only; also stores grouped OOF)
python -m src.ara.cli baselines

# 3. three backbones; each predicts dev-test and test
python -m src.ara.cli train --config configs/ara/marbert.yaml --name e2_marbert_local --predict-splits dev_test,test
python -m src.ara.cli train --config configs/ara/arabert.yaml --name e2_arabert_local --predict-splits dev_test,test
python -m src.ara.cli train --config configs/ara/araelectra.yaml --name e2_araelectra_local --predict-splits dev_test,test

# 4. gated lexical ablation
python -m src.ara.cli train --config configs/ara/gated_marbert.yaml --name e4_gated --predict-splits dev_test,test

# 5. ensemble, OOF-only selection, dev-test once
python -m src.ara.cli final --runs e2_marbert_local,e2_araelectra_local --score-dev-test

# 6. official test once, then publish
python -m src.ara.cli final --runs e2_marbert_local,e2_araelectra_local --score-dev-test --score-test
python -m src.ara.cli report --reference a1_sbert
python -m src.ara.cli error-analysis
python scripts/export_outputs_ara.py
```

The test split is scored once, after the weights and threshold are frozen. The
frozen threshold (0.48) came from nested out-of-fold calibration; it is not
changed after the test read, even though `t=0.5` scores higher on test.

---

## Evaluating a submission

```powershell
python scorer/evaluate.py -g data/english/test_en_labeled.tsv -p outputs_english/preds/task1_mono_english.tsv
python scorer/evaluate.py -g data/german/test_de_labeled.tsv -p outputs_german/preds/task1_mono_german_G8.tsv
python scorer/evaluate.py -g data/italian/test_it_labeled.tsv -p outputs_italian/preds/task1_mono_italian.tsv
```

Expected output for the published English submission:

```text
macro-F1: 0.7396   macro-P: 0.7301   macro-R: 0.7601
SUBJ-F1:  0.6458   SUBJ-P:  0.5794   SUBJ-R:  0.7294
accuracy: 0.7733
```

Expected output for the German `G8` submission (`GElectra-large + Sentimen (WCE)`):

```text
macro-F1: 0.8546   macro-P: 0.8570   macro-R: 0.8525
SUBJ-F1:  0.8069   SUBJ-P:  0.8174   SUBJ-R:  0.7966
accuracy: 0.8703
```

The submission keeps the header `sentence_id<TAB>label`, which this scorer
version requires.

The Arabic submission is checked the same way:

```bash
python scorer/evaluate.py -g data/arabic/test_ar_labeled.tsv -p outputs_arabic/preds/task1_mono_arabic.tsv
```

```text
macro-F1: 0.5516   macro-P: 0.5793   macro-R: 0.5942
SUBJ-F1:  0.4781   SUBJ-P:  0.3716   SUBJ-R:  0.6699
accuracy: 0.5637
```

---

## Notes on scope

- Only the monolingual setting is covered. The multilingual and zero-shot
  settings are out of scope.
- `dev-test` served as the internal validation split for backbone and ablation
  screening, so it was observed more than once during development. The official
  `test` split was never used for model selection.
- Backbone and ablation screening used a single seed (42). Seed variance is
  quantified by the five final seeds: dev-test macro-F1 0.7178 ± 0.0225.
- An earlier 3-epoch variant reached 0.7602 on `test`. It was superseded by the
  6-epoch fit, which is selected on `dev-test` only; both numbers are recorded in
  the course report rather than mixed into one ranking.
- The Arabic arm uses a frozen 5-fold `StratifiedGroupKFold` split grouped by
  article. `dev-test` was scored once after freezing the ensemble; `test` was
  scored once at the end. The calibrated threshold 0.48 is reported unchanged
  even though `t=0.5` scores higher on the OBJ-heavy test set (prior shift).
- Arabic training used no seed averaging. Fold variance is about ±0.02 macro-F1,
  so differences below that are not treated as evidence.

---

## Data and credits

The datasets are released by the CLEF 2025 CheckThat! Lab under
**CC BY-NC-SA 4.0** (see `data/*/Licenses_by-nc-sa_4.0_legalcode.txt`). They are
included here for course reproducibility only.

- Task website: <https://checkthat.gitlab.io/clef2025/task1/>
- Ruggeri et al., *Overview of the CLEF-2025 CheckThat! Lab Task 1 on
  Subjectivity in News Articles*, CEUR-WS Vol-4038, paper 51.
- Antici et al., *A Corpus for Sentence-level Subjectivity Detection on English
  News Articles*, COLING-LREC 2024.
- Suwaileh et al., *ThatiAR: Subjectivity Detection in Arabic News Sentences*,
  arXiv:2406.05559.
