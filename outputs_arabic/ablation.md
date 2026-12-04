# Cross-validation ablation

Primary estimate: 5-fold article-grouped CV on train + dev (2,913 rows).
The nested column selects the threshold on the other four folds and applies it to the held-out fold.
The full-OOF threshold is for deployment only and is not the headline CV estimate.

| Experiment | Description | n | macro-F1 t=0.5 | Nested macro-F1 | 95% CI | Fold mean ± SD | Delta vs reference | p |
|---|---|---:|---:|---:|---:|---:|---:|
| E0 | E0 baseline SBERT + logistic regression (grouped OOF) | 2913 | 0.5007 | 0.4977 | [0.4793, 0.5158] | 0.4926 ± 0.0142 | +0.0000 | 1.0000 |
| E1a | E1a MARBERTv2, local MPS | 2913 | 0.5674 | 0.5655 | [0.5471, 0.5840] | 0.5623 ± 0.0192 | +0.0679 | 0.0000 |
| E1b | E1b AraBERTv2, local MPS | 2913 | 0.5553 | 0.5532 | [0.5348, 0.5707] | 0.5475 ± 0.0251 | +0.0555 | 0.0000 |
| E1c | E1c AraELECTRA, local MPS | 2913 | 0.5469 | 0.5404 | [0.5224, 0.5586] | 0.4997 ± 0.1128 | +0.0427 | 0.0020 |
| E2 | E2 MARBERTv2 + gated TF-IDF/POS/cue branch | 2913 | 0.5565 | 0.5565 | [0.5384, 0.5756] | 0.5550 ± 0.0082 | +0.0589 | 0.0000 |
| E3 | E3 MARBERTv2 + 3D sentiment concat | 2913 | 0.5667 | 0.5631 | [0.5459, 0.5823] | 0.5573 ± 0.0171 | +0.0657 | 0.0000 |
| E4 | E4 MARBERTv2 + class-weighted CE (no smoothing) | 2913 | 0.5618 | 0.5587 | [0.5406, 0.5771] | 0.5577 ± 0.0132 | +0.0609 | 0.0000 |
| E5 | E5 MARBERTv2 + focal loss (gamma=2) | 2913 | 0.5596 | 0.5596 | [0.5410, 0.5779] | 0.5576 ± 0.0162 | +0.0618 | 0.0000 |

Reference for paired comparisons: `E0` (`a1_sbert`).

A difference smaller than one fold standard deviation is not treated as evidence.
The test set is not touched by this report.
