# RM2 FULL

| Kontrol | Kode | Model | Dev Macro-F1 | Dev-Test Macro-F1 | Test Macro-F1 | Dev-Test SUBJ-F1 | Test SUBJ-F1 | Delta vs Kontrol (Dev-Test) |
|---|---|---|---|---|---|---|---|---|
| C | C | Focal loss (gamma=2), no sentiment | 0.7449 | 0.7428 | — | 0.6094 | — | 0.0000 |
| C | E | Sentiment 1D + concat | 0.7394 | 0.7350 | — | 0.6041 | — | -0.0079 |
| C | F | Sentiment 3D + concat | 0.7470 | 0.6939 | — | 0.5490 | — | -0.0490 |
| C | G2 | Sentiment 3D + gated (proj 16, bias -2) | 0.7163 | 0.7083 | — | 0.5758 | — | -0.0345 |
| B | B | Class-weighted CE, no sentiment | 0.7718 | 0.7078 | — | 0.5495 | — | 0.0000 |
| B | J | CW-CE + sentiment 3D gated | 0.7294 | 0.6941 | — | 0.5291 | — | -0.0136 |
| B | J+ | CW-CE + sentiment 3D concat | 0.7303 | 0.6858 | — | 0.5306 | — | -0.0220 |
