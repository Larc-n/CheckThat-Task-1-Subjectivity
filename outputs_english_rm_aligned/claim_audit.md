# Claim audit - English RM1-RM4

Every number used by the paper tables is checked against a frozen artifact.

| Claim | Expected | Actual | Status | Artifact | Field |
|---|---:|---:|---|---|---|
| Baseline dev-test Macro-F1 | 0.6329 | 0.6329 | verified | `artifacts/eng/baseline/metrics_dev_test.json` | `macro_f1` |
| Baseline test Macro-F1 | 0.5370 | 0.5370 | verified | `artifacts/eng/baseline/metrics_test.json` | `macro_f1` |
| ModernBERT dev-test Macro-F1 | 0.7094 | 0.7094 | verified | `artifacts/eng/runs/i1_modernbert_s42/metrics_dev_test.json` | `macro_f1` |
| mDeBERTa dev-test Macro-F1 | 0.7294 | 0.7294 | verified | `artifacts/eng/runs/i2_mdeberta_s42/metrics_dev_test.json` | `macro_f1` |
| CE dev-test Macro-F1 | 0.6852 | 0.6852 | verified | `artifacts/eng/runs/a_ce_nosent_s42/metrics_dev_test.json` | `macro_f1` |
| CW-CE dev-test Macro-F1 | 0.7078 | 0.7078 | verified | `artifacts/eng/runs/b_weighted_ce_nosent_s42/metrics_dev_test.json` | `macro_f1` |
| Focal dev-test Macro-F1 | 0.7428 | 0.7428 | verified | `artifacts/eng/runs/c_focal_nosent_s42/metrics_dev_test.json` | `macro_f1` |
| Sentiment 1D concat dev-test Macro-F1 | 0.7350 | 0.7350 | verified | `artifacts/eng/runs/e_sent1_concat_s42/metrics_dev_test.json` | `macro_f1` |
| Sentiment 3D concat dev-test Macro-F1 | 0.6939 | 0.6939 | verified | `artifacts/eng/runs/f_sent3_concat_s42/metrics_dev_test.json` | `macro_f1` |
| Sentiment 3D gated dev-test Macro-F1 | 0.7083 | 0.7083 | verified | `artifacts/eng/runs/g2_sent3_gated_bg2_s42/metrics_dev_test.json` | `macro_f1` |
| CW-CE + sentiment gated dev-test Macro-F1 | 0.6941 | 0.6941 | verified | `artifacts/eng/runs/j_weighted_ce_sent3_gated_s42/metrics_dev_test.json` | `macro_f1` |
| Final ensemble dev-test Macro-F1 | 0.7454 | 0.7454 | verified | `artifacts/eng/final/final_modernbert_best_dev_test/metrics_dev_test.json` | `macro_f1` |
| Final ensemble test Macro-F1 | 0.7396 | 0.7396 | verified | `artifacts/eng/final/final_modernbert_best_test/metrics_test.json` | `macro_f1` |
| Final test SUBJ-F1 | 0.6458 | 0.6458 | verified | `artifacts/eng/final/final_modernbert_best_test/metrics_test.json` | `subj_f1` |
| Final test accuracy | 0.7733 | 0.7733 | verified | `artifacts/eng/final/final_modernbert_best_test/metrics_test.json` | `accuracy` |
| Final test ECE | 0.1055 | 0.1055 | verified | `artifacts/eng/final/final_modernbert_best_test/metrics_test.json` | `ece` |
| Final test Brier | 0.1780 | 0.1780 | verified | `artifacts/eng/final/final_modernbert_best_test/metrics_test.json` | `brier` |
| Delta vs baseline (test) | 0.2025 | 0.2025 | verified | `outputs_english/metrics/bootstrap_test_vs_baseline.json` | `delta` |
| Bootstrap CI low | 0.1332 | 0.1332 | verified | `outputs_english/metrics/bootstrap_test_vs_baseline.json` | `ci_low` |
| Bootstrap CI high | 0.2699 | 0.2699 | verified | `outputs_english/metrics/bootstrap_test_vs_baseline.json` | `ci_high` |
| Bootstrap p-value | 0.0010 | 0.0010 | verified | `outputs_english/metrics/bootstrap_test_vs_baseline.json` | `p_value` |
| CV median threshold | 0.5900 | 0.5900 | verified | `artifacts/eng/runs/cv_modernbert_best_s42/cv_results.json` | `tau_median` |
| OOF Macro-F1 at median threshold | 0.7724 | 0.7724 | verified | `artifacts/eng/runs/cv_modernbert_best_s42/cv_results.json` | `oof_metrics_at_median_tau.macro_f1` |
| Seed mean dev-test Macro-F1 | 0.7178 | 0.7178 | verified | `artifacts/eng/final/seed_summary_final.json` | `aggregate.dev_test_macro_f1.mean` |
| Seed std dev-test Macro-F1 | 0.0225 | 0.0225 | verified | `artifacts/eng/final/seed_summary_final.json` | `aggregate.dev_test_macro_f1.std` |
| Archived 3-epoch test Macro-F1 | 0.7602 | 0.7602 | verified | `artifacts/eng/final/archive_3epoch_test/metrics_test.json` | `macro_f1` |
| Ensemble gain vs best single (dev-test) | 0.0025 | 0.0025 | verified | `artifacts/eng/final/final_modernbert_best_dev_test/metrics_dev_test.json` | `macro_f1 - c_focal_nosent_s42.macro_f1` |
| Ensemble gain vs seed mean (dev-test) | 0.0276 | 0.0276 | verified | `artifacts/eng/final/seed_summary_final.json` | `aggregate.dev_test_macro_f1.mean` |
| Archive advantage over final (test) | 0.0206 | 0.0206 | verified | `artifacts/eng/final/archive_3epoch_test/metrics_test.json` | `macro_f1 - final.macro_f1` |
| I2* clean dev-test Macro-F1 | 0.7451 | 0.7451 | verified | `artifacts/eng/runs/rm1_i2_nosent_s42/metrics_dev_test.json` | `macro_f1` |
| I3* clean dev-test Macro-F1 | 0.7364 | 0.7364 | verified | `artifacts/eng/runs/rm1_i3_nosent_s42/metrics_dev_test.json` | `macro_f1` |
| I4* clean dev-test Macro-F1 | 0.6844 | 0.6844 | verified | `artifacts/eng/runs/rm1_i4_nosent_s42/metrics_dev_test.json` | `macro_f1` |
| I5* clean dev-test Macro-F1 | 0.7197 | 0.7197 | verified | `artifacts/eng/runs/rm1_i5_nosent_s42/metrics_dev_test.json` | `macro_f1` |
| I6* clean dev-test Macro-F1 | 0.6171 | 0.6171 | verified | `artifacts/eng/runs/rm1_i6_nosent_s42/metrics_dev_test.json` | `macro_f1` |
| CW-CE + concat dev-test Macro-F1 | 0.6858 | 0.6858 | verified | `artifacts/eng/runs/rm2_cwce_sent3_concat_s42/metrics_dev_test.json` | `macro_f1` |

## Protocol notes

- Test is evaluated once for the frozen final system. RM1-RM3 rows without a
  test value were never scored on test and are reported as '-'; they are not
  hidden results.
- The final seed runs report dev Macro-F1 = 1.0 because they are trained on
  train+dev and evaluated on dev in-sample. That value is excluded from the
  paper tables.
- mDeBERTa-v3 (0.7294) outperforms ModernBERT (0.7094) on dev-test; the paper
  must not claim ModernBERT is the best backbone.
- I1-I6 were trained with the proposal config (focal + gated FinBERT sentiment).
  RM1 is therefore a backbone comparison inside the full pipeline, not an
  encoder-only ablation; only ModernBERT has a clean no-sentiment control (C).
- The hybrid I2*-I6* reruns remove the sentiment branch. They use focal loss and
  smaller batches with gradient checkpointing on the 6 GB GPU; see the YAML
  configs under configs/eng/rm1/ for the exact per-backbone batch sizes.
- Sentiment features did not improve Macro-F1 in any matched comparison.
- The archived 3-epoch ensemble scores 0.7602 on test, above the final
  6-epoch system (0.7396); the 6-epoch model remains final by protocol.
