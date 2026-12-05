# RM1

| Kode | Model | Dev Macro-F1 | Dev-Test Macro-F1 | Test Macro-F1 | Dev-Test SUBJ-F1 | Test SUBJ-F1 | Delta vs B0 (Dev-Test) |
|---|---|---|---|---|---|---|---|
| B0 | SBERT + Logistic Regression (official baseline) | 0.7271 | 0.6329 | 0.5370 | 0.4508 | 0.4074 | — |
| I1 | ModernBERT-base + gated FinBERT | 0.7294 | 0.7094 | — | 0.5551 | — | 0.0765 |
| I2 | mDeBERTa-v3-base + gated FinBERT | 0.7726 | 0.7294 | — | 0.5818 | — | 0.0965 |
| I3 | DeBERTa-v3-base + gated FinBERT | 0.7986 | 0.7119 | — | 0.5368 | — | 0.0790 |
| I4 | XLM-RoBERTa-base + gated FinBERT | 0.7387 | 0.6863 | — | 0.5158 | — | 0.0534 |
| I5 | XLM-RoBERTa-large + gated FinBERT | 0.8081 | 0.7232 | — | 0.5740 | — | 0.0904 |
| I6 | NeoBERT + gated FinBERT | 0.6905 | 0.6576 | — | 0.5175 | — | 0.0247 |
