# Ensemble and calibration

| Item | Value |
|---|---|
| Runs | e2_marbert_local, e2_araelectra_local |
| Weights | {"e2_marbert_local": 0.8, "e2_araelectra_local": 0.2} |
| Frozen threshold | 0.48 |
| OOF t=0.5 | 0.5628 |
| OOF calibrated | 0.5751 |
| OOF 95% CI | [0.5573, 0.5930] |
| Dev-test calibrated | 0.5350 |
| Test calibrated | 0.5516 |
| Test t=0.5 | 0.5671 |

The test labels are read only when `--score-test` is passed.
