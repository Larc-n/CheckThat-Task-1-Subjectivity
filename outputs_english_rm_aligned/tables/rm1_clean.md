# RM1 CLEAN

| Kode | Model | Dev Macro-F1 | Dev-Test Macro-F1 | Test Macro-F1 | Dev-Test SUBJ-F1 | Test SUBJ-F1 | Delta vs B0 (Dev-Test) |
|---|---|---|---|---|---|---|---|
| B0 | SBERT + Logistic Regression (official baseline) | 0.7271 | 0.6329 | 0.5370 | 0.4508 | 0.4074 | — |
| C | ModernBERT-base (no sentiment) | 0.7449 | 0.7428 | — | 0.6094 | — | 0.1099 |
| I2* | mDeBERTa-v3-base (no sentiment) | 0.7975 | 0.7451 | — | 0.6167 | — | 0.1123 |
| I3* | DeBERTa-v3-base (no sentiment) | 0.8076 | 0.7364 | — | 0.5877 | — | 0.1035 |
| I4* | XLM-RoBERTa-base (no sentiment) | 0.7571 | 0.6844 | — | 0.5175 | — | 0.0516 |
| I5* | XLM-RoBERTa-large (no sentiment) | 0.7921 | 0.7197 | — | 0.5662 | — | 0.0868 |
| I6* | NeoBERT (no sentiment) | 0.6481 | 0.6171 | — | 0.5000 | — | -0.0158 |
