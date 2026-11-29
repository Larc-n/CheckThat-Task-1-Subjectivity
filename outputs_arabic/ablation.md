# Cross-validation ablation

Primary estimate: 5-fold article-grouped CV on train + dev (2,913 rows).
The nested column selects the threshold on the other four folds and applies it to the held-out fold.
The full-OOF threshold is for deployment only and is not the headline CV estimate.

| Experiment | Description | macro-F1 t=0.5 | Nested macro-F1 | 95% CI | Fold mean ± SD | Delta vs reference | p |
|---|---|---:|---:|---:|---:|---:|---:|
| a0_majority | A0 majority class | 0.3626 | 0.3626 | [0.3626, 0.3626] | 0.3626 ± 0.0002 | -0.1351 | 0.0000 |
| a1_sbert | E1 SentenceBERT + logistic regression | 0.5007 | 0.4977 | [0.4793, 0.5158] | 0.4926 ± 0.0142 | +0.0000 | 1.0000 |
| a1b_tfidf | Control char TF-IDF + logistic regression | 0.5304 | 0.5333 | [0.5154, 0.5507] | 0.5333 ± 0.0321 | +0.0355 | 0.0030 |
| e2_arabert_local | E2 AraBERTv2, local MPS | 0.5553 | 0.5532 | [0.5348, 0.5707] | 0.5475 ± 0.0251 | +0.0555 | 0.0000 |
| e2_araelectra_local | E2 AraELECTRA, local MPS | 0.5469 | 0.5404 | [0.5224, 0.5586] | 0.4997 ± 0.1128 | +0.0427 | 0.0020 |
| e2_marbert_local | E2 MARBERTv2, local MPS | 0.5674 | 0.5655 | [0.5471, 0.5840] | 0.5623 ± 0.0192 | +0.0679 | 0.0000 |
| e4_gated | E4 best backbone + gated TF-IDF/POS/cue branch | 0.5565 | 0.5565 | [0.5384, 0.5756] | 0.5550 ± 0.0082 | +0.0589 | 0.0000 |

Reference for paired comparisons: `a1_sbert`.

A difference smaller than one fold standard deviation is not treated as evidence.
The official test set is not touched by this report.
