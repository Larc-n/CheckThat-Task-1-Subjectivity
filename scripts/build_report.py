"""Build the final English results report from artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "artifacts" / "eng" / "runs"
BASELINE = ROOT / "artifacts" / "eng" / "baseline"
SVM = ROOT / "artifacts" / "eng" / "baseline_tfidf_svm"
FINAL = ROOT / "artifacts" / "eng" / "final"
REPORTS = ROOT / "reports" / "eng"


def load(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    raw = path.read_bytes()
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        text = raw.decode("utf-16")
    else:
        text = raw.decode("utf-8-sig")
    return json.loads(text)


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def pct(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.1f}%"


def metric(run: str, split: str) -> dict[str, Any] | None:
    return load(RUNS / run / f"metrics_{split}.json")


def run_summary(run: str) -> dict[str, Any] | None:
    return load(RUNS / run / "summary.json")


def ci_text(metrics: dict[str, Any] | None) -> str:
    if not metrics:
        return "—"
    boot = metrics.get("bootstrap") or {}
    if "ci_low" not in boot:
        return "—"
    return f"[{boot['ci_low']:.4f}, {boot['ci_high']:.4f}]"


def table_row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def signed(value: float | None) -> str:
    return "—" if value is None else f"{value:+.4f}"


def macro_f1_at(
    probs_path: Path,
    gold_path: Path,
    threshold: float,
) -> float | None:
    if not probs_path.exists() or not gold_path.exists():
        return None
    probs = np.load(probs_path)
    with gold_path.open(encoding="utf-8") as handle:
        labels = np.array(
            [
                1 if row["label"].strip().upper() == "SUBJ" else 0
                for row in csv.DictReader(handle, delimiter="\t")
            ]
        )
    if len(labels) != len(probs):
        return None
    predictions = (probs >= threshold).astype(int)
    scores = []
    for label in (0, 1):
        tp = int(((predictions == label) & (labels == label)).sum())
        fp = int(((predictions == label) & (labels != label)).sum())
        fn = int(((predictions != label) & (labels == label)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
    return sum(scores) / 2


def main() -> None:
    audit = load(ROOT / "artifacts" / "eng" / "audit" / "split_stats.json") or {}
    cv = load(RUNS / "cv_modernbert_best_s42" / "cv_results.json") or {}
    final_dev = load(FINAL / "final_modernbert_best_dev_test" / "metrics_dev_test.json") or {}
    final_test = load(FINAL / "final_modernbert_best_test" / "metrics_test.json") or {}
    base_dev = load(BASELINE / "metrics_dev_test.json") or {}
    base_test = load(BASELINE / "metrics_test.json") or {}
    boot_dev = load(FINAL / "bootstrap_dev_test_vs_baseline.json") or {}
    boot_test = load(FINAL / "bootstrap_test_vs_baseline.json") or {}
    seed_g2 = load(FINAL / "seed_summary_g2.json") or {}
    seed_final = load(FINAL / "seed_summary_final.json") or {}
    errors = load(REPORTS / "error_analysis_test.json") or {}
    patterns = load(REPORTS / "error_patterns_test.json") or {}
    reliability = load(REPORTS / "reliability_test.json") or {}

    final_threshold = final_test.get("threshold", cv.get("tau_median"))
    threshold_text = (
        "—" if final_threshold is None else f"{float(final_threshold):.2f}"
    )

    seed_rows = seed_final.get("runs", [])
    seed_scores = [
        float(row["dev_test_macro_f1"])
        for row in seed_rows
        if row.get("dev_test_macro_f1") is not None
    ]
    seed_mean = sum(seed_scores) / len(seed_scores) if seed_scores else None
    seed_best = max(seed_scores) if seed_scores else None
    ensemble_delta = (
        float(final_dev["macro_f1"]) - seed_mean
        if final_dev.get("macro_f1") is not None and seed_mean is not None
        else None
    )
    cm = final_dev.get("confusion_matrix") or [[0, 0], [0, 0]]
    pred_subj = int(cm[0][1]) + int(cm[1][1])
    gold_subj = int(cm[1][0]) + int(cm[1][1])
    ensemble_at_05 = macro_f1_at(
        FINAL / "final_modernbert_best_dev_test" / "dev_test_probs.npy",
        ROOT / "data" / "english" / "dev_test_en.tsv",
        0.5,
    )

    ablation_a = metric("a_ce_nosent_s42", "dev_test") or {}
    ablation_c = metric("c_focal_nosent_s42", "dev_test") or {}
    ablation_g2 = metric("g2_sent3_gated_bg2_s42", "dev_test") or {}
    a_f1 = ablation_a.get("macro_f1")
    c_f1 = ablation_c.get("macro_f1")
    g2_f1 = ablation_g2.get("macro_f1")
    c_vs_a = None if a_f1 is None or c_f1 is None else c_f1 - a_f1
    g2_vs_c = None if c_f1 is None or g2_f1 is None else g2_f1 - c_f1

    cv_epochs = [
        int(fold["best_epoch"])
        for fold in cv.get("folds", [])
        if fold.get("best_epoch") is not None
    ]
    cv_epoch_median = None
    if cv_epochs:
        ordered_epochs = sorted(cv_epochs)
        mid = len(ordered_epochs) // 2
        cv_epoch_median = (
            ordered_epochs[mid]
            if len(ordered_epochs) % 2
            else (ordered_epochs[mid - 1] + ordered_epochs[mid]) / 2
        )

    final_epochs = None
    for row in seed_rows:
        summary = load(RUNS / row["run"] / "summary.json")
        if summary and summary.get("epochs") is not None:
            final_epochs = int(summary["epochs"])
            break

    i5_history = load(RUNS / "i5_xlmr_large_s42" / "history.json") or []
    i5_epochs = len(i5_history) if isinstance(i5_history, list) and i5_history else None

    lines: list[str] = []
    lines.append("# English Monolingual Subjectivity Detection — Final Report")
    lines.append("")
    lines.append(
        "Specification: `Projek/DeepLearning CLEF.md`, English sections §3.1.4–§3.5. "
        "All task metrics below were produced in this repository; Macro-F1, "
        "SUBJ-F1 and accuracy were verified with the official `scorer/evaluate.py` "
        "on the official English splits. ECE, Brier and bootstrap intervals are "
        "computed by the in-repo metric code."
    )
    lines.append("")

    lines.append("## Executive summary")
    lines.append("")
    lines.append(
        f"- **Official test (300 sentences): Macro-F1 = {fmt(final_test.get('macro_f1'))}** "
        f"(95% CI {ci_text(final_test)}), SUBJ-F1 = {fmt(final_test.get('subj_f1'))}, "
        f"accuracy = {fmt(final_test.get('accuracy'))}."
    )
    lines.append(
        f"- **Official baseline (SBERT + Logistic Regression) on the same test file: "
        f"Macro-F1 = {fmt(base_test.get('macro_f1'))}, SUBJ-F1 = {fmt(base_test.get('subj_f1'))}, "
        f"accuracy = {fmt(base_test.get('accuracy'))}.**"
    )
    lines.append(
        f"- Paired bootstrap improvement on test: Δ = {fmt(boot_test.get('delta'))} "
        f"(95% CI [{fmt(boot_test.get('ci_low'))}, {fmt(boot_test.get('ci_high'))}], "
        f"p = {fmt(boot_test.get('p_value'))})."
    )
    lines.append(
        f"- Final system: five-seed probability ensemble of ModernBERT-base with "
        f"3-dimensional frozen FinBERT sentiment features, gated fusion "
        f"(projection 16, gate bias −2), focal loss (γ = 2), trained on "
        f"`train + dev` (1,292 sentences) for "
        f"{final_epochs if final_epochs is not None else '—'} epochs; decision "
        f"threshold τ = {threshold_text} from 5-fold out-of-fold calibration."
    )
    lines.append(
        f"- Final dev-test check (484 sentences): "
        f"Macro-F1 = {fmt(final_dev.get('macro_f1'))}, SUBJ-F1 = {fmt(final_dev.get('subj_f1'))}, "
        f"accuracy = {fmt(final_dev.get('accuracy'))}. The official test split was "
        f"not used for model selection; the final ensemble is evaluated on it only "
        f"after the configuration and threshold are frozen."
    )
    lines.append("")

    lines.append("## 1. Data audit")
    lines.append("")
    lines.append(
        "| Split | n | OBJ | SUBJ | % SUBJ | OBJ:SUBJ | words p95 | tokens p95 | tokens max | >256 | exact dupes |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for split in ["train", "dev", "dev_test", "test"]:
        row = audit.get(split)
        if not row:
            continue
        counts = row["label_counts"]
        lines.append(
            table_row(
                [
                    f"`{split}`",
                    str(row["n"]),
                    str(counts.get("OBJ", 0)),
                    str(counts.get("SUBJ", 0)),
                    pct(row["subj_ratio"]),
                    f"{row['obj_to_subj']:.2f}",
                    f"{row['word_p95']:.1f}",
                    f"{row['token_p95']:.1f}",
                    str(row["token_max"]),
                    pct(row["truncation_rate"]),
                    str(row["duplicate_sentences"]),
                ]
            )
        )
    lines.append("")
    lines.append(
        "No sentence exceeds 256 tokens in any split, so head truncation at 256 "
        "and the 192+64 alternative are identical on this corpus (confirmed by "
        "run `i_headtail_s42`). The proposal text states 48.1% SUBJ on dev; the "
        "released file contains 240/462 = 51.9%, which is what all experiments use."
    )
    lines.append("")

    lines.append("## 2. Protocol")
    lines.append("")
    lines.append(
        "- Splits: official `train` (830), `dev` (462), `dev-test` (484), `test` (300). "
        "No sentence-id overlap across splits."
    )
    lines.append(
        "- Model selection and threshold calibration: 5-fold stratified CV on "
        "`train + dev` (1,292). Threshold grid 0.10–0.90, step 0.01; the reported "
        "threshold is the median of the five per-fold optima."
    )
    if (
        final_epochs is not None
        and cv_epoch_median is not None
        and final_epochs == cv_epoch_median
    ):
        epoch_text = f"fixed at the CV median best epoch ({final_epochs} epochs)"
    else:
        epoch_text = f"fixed at {final_epochs if final_epochs is not None else '—'} epochs"
        if cv_epoch_median is not None:
            epoch_text += (
                f" (current CV median best epoch = {cv_epoch_median:g}; see §10)"
            )
    lines.append(
        f"- Final fit: `train + dev`, {epoch_text}, five seeds (42–46), probability "
        "averaging. The final ensemble is checked on `dev-test`; `test` is used only "
        "for the final frozen evaluation. Earlier backbone and ablation comparisons "
        "also use `dev-test` as the internal validation split, following the "
        "proposal's Table 3.3; the official `test` split is never used for model "
        "selection."
    )
    lines.append(
        "- Hardware: NVIDIA RTX 4050 Laptop, 6 GB VRAM, FP16 autocast, batch 16 "
        "(base encoders), batch 8 (XLM-R-base, NeoBERT), batch 4 + gradient "
        "accumulation and gradient checkpointing (XLM-R-large)."
    )
    lines.append("")

    lines.append("## 3. Stage 1 — backbone comparison")
    lines.append("")
    lines.append(
        "Single seed (42), identical architecture (3-dim sentiment, gated fusion, "
        "projection 128, focal loss γ = 2), early stopping on `dev`, threshold "
        "calibrated on `dev`. This is the controlled backbone comparison. I0 and "
        "I0b use their default decision rules; the transformer rows use the "
        "dev-calibrated threshold."
    )
    lines.append("")
    lines.append(
        "| ID | Encoder | Params | Dev Macro-F1 | Dev-test Macro-F1 | Dev-test SUBJ-F1 | Dev-test Acc | Train time |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")

    backbones = [
        ("I0", "SBERT + Logistic Regression (official baseline)", None, None, base_dev, None),
        ("I0b", "TF-IDF (1–2 gram) + Linear SVM", None, None, load(SVM / "metrics_dev_test.json"), None),
        ("I1", "ModernBERT-base", "i1_modernbert_s42", "149.8M", None, None),
        ("I2", "mDeBERTa-v3-base", "i2_mdeberta_s42", "279.0M", None, None),
        ("I3", "DeBERTa-v3-base", "i3_deberta_s42", "184.6M", None, None),
        ("I4", "XLM-RoBERTa-base", "i4_xlmr_base_s42", "278.8M", None, None),
        ("I5", "XLM-RoBERTa-large", "i5_xlmr_large_s42", "561.2M", None, None),
        ("I6", "NeoBERT", "i6_neobert_s42", "222.5M", None, None),
    ]
    for ident, name, run, params, explicit_metrics, _ in backbones:
        if explicit_metrics is not None:
            m = explicit_metrics
            dev_m = load(BASELINE / "metrics_dev.json") if ident == "I0" else load(SVM / "metrics_dev.json")
            lines.append(
                table_row(
                    [
                        ident,
                        name,
                        "—",
                        fmt(dev_m.get("macro_f1")) if dev_m else "—",
                        f"**{fmt(m.get('macro_f1'))}**",
                        fmt(m.get("subj_f1")),
                        fmt(m.get("accuracy")),
                        "—",
                    ]
                )
            )
            continue
        if run is None:
            continue
        summary = run_summary(run)
        m = metric(run, "dev_test")
        if summary is None or m is None:
            lines.append(table_row([ident, name, params, "—", "not completed", "—", "—", "—"]))
            continue
        lines.append(
            table_row(
                [
                    ident,
                    name,
                    params,
                    fmt(summary.get("dev", {}).get("macro_f1_at_tau")),
                    f"**{fmt(m.get('macro_f1'))}**",
                    fmt(m.get("subj_f1")),
                    fmt(m.get("accuracy")),
                    f"{summary.get('train_seconds', 0) / 60:.1f} min",
                ]
            )
        )
    lines.append("")
    completed = []
    for ident, name, run, _params, explicit_metrics, _ in backbones:
        if run is None:
            continue
        m = metric(run, "dev_test")
        if m is not None:
            completed.append((m["macro_f1"], ident, name))
    if completed:
        best_f1, best_id, best_name = max(completed)
        best_single_text = f"{seed_best:.4f}" if seed_best is not None else "—"
        lines.append(
            f"The strongest completed backbone under the common architecture was "
            f"**{best_name} ({best_id})** at dev-test Macro-F1 = {best_f1:.4f}. "
            f"The final model is the tuned ModernBERT G2 variant: dev-test "
            f"{best_single_text} for the best single final seed and "
            f"{fmt(final_dev.get('macro_f1'))} for the five-seed ensemble at the "
            f"shared threshold. G2 was frozen as the proposed configuration; the "
            f"ablation shows that focal loss supplies most of the gain, while the "
            f"gated sentiment projection does not improve dev-test Macro-F1 at this "
            f"threshold. A five-seed final run of the strongest backbone was not "
            f"executed."
        )
        lines.append("")
        lines.append(
            "Dev and dev-test rankings diverge sharply: DeBERTa-v3-base has the best "
            "dev Macro-F1 (0.7986) but only 0.7119 on dev-test, consistent with the "
            "prior shift from 51.9% SUBJ on dev to 25.2% on dev-test. This is why the "
            "final threshold is calibrated on out-of-fold predictions rather than on "
            "dev."
        )
        lines.append("")
    i5_metrics = metric("i5_xlmr_large_s42", "dev_test")
    i4_metrics = metric("i4_xlmr_base_s42", "dev_test")
    if i5_metrics:
        i5_f1_value = (
            float(i5_metrics["macro_f1"])
            if i5_metrics.get("macro_f1") is not None
            else None
        )
        i4_f1_value = (
            float(i4_metrics["macro_f1"])
            if i4_metrics and i4_metrics.get("macro_f1") is not None
            else None
        )
        i5_delta = (
            i5_f1_value - i4_f1_value
            if i5_f1_value is not None and i4_f1_value is not None
            else None
        )
        i5_summary = run_summary("i5_xlmr_large_s42") or {}
        i5_best = i5_summary.get("best_epoch")
        lines.append(
            "I5 (XLM-R-large) completed with Adafactor, batch 4, gradient "
            "accumulation 8 and gradient checkpointing. It used early stopping with "
            f"patience 2 and ran {i5_epochs if i5_epochs is not None else '—'} "
            f"epochs (best epoch {i5_best if i5_best is not None else '—'}), reaching "
            f"dev-test Macro-F1 = {fmt(i5_metrics.get('macro_f1'))}. It "
            f"{'improved over' if i5_delta is not None and i5_delta > 0 else 'differed from'} "
            f"XLM-R-base ({fmt(i4_metrics.get('macro_f1')) if i4_metrics else '—'}) by "
            f"{signed(i5_delta)} but stayed below the base-size encoders, so the "
            "extra 280M parameters did not close the gap on 830 training sentences."
        )
    else:
        lines.append(
            "I5 (XLM-R-large) did not complete under the 6 GB budget: full "
            "fine-tuning ran at roughly 10 minutes per epoch with gradient "
            "checkpointing, so it was stopped to protect the primary experimental "
            "budget. It is reported as not completed rather than as a fabricated "
            "number."
        )
    lines.append("")

    lines.append("## 4. Stage 2 — component ablation (ModernBERT-base, seed 42)")
    lines.append("")
    lines.append(
        "All rows use the same encoder, optimizer, schedule and seed; only the "
        "listed component changes. Differences below roughly ±0.03 on 484 dev-test "
        "sentences are within seed noise (see §5)."
    )
    lines.append("")
    lines.append(
        "| ID | Configuration | Dev-test Macro-F1 | SUBJ-F1 | Acc | Δ Macro-F1 vs base |"
    )
    lines.append("|---|---|---:|---:|---:|---:|")
    base_ref = metric("i1_modernbert_s42", "dev_test")
    base_ref_f1 = base_ref.get("macro_f1") if base_ref else None
    ablations = [
        ("A", "CE, no sentiment", "a_ce_nosent_s42"),
        ("B", "class-weighted CE, no sentiment", "b_weighted_ce_nosent_s42"),
        ("C", "focal loss, no sentiment", "c_focal_nosent_s42"),
        ("E", "sentiment 1-dim + concat", "e_sent1_concat_s42"),
        ("F", "sentiment 3-dim + concat", "f_sent3_concat_s42"),
        ("G", "sentiment 3-dim + gated (proj 128)", "i1_modernbert_s42"),
        ("G2", "sentiment 3-dim + gated (proj 16, gate bias −2)", "g2_sent3_gated_bg2_s42"),
        ("H", "mean pooling", "h_meanpool_s42"),
        ("I", "head+tail 192+64 truncation", "i_headtail_s42"),
        ("J", "class-weighted CE + sentiment 3 + gated", "j_weighted_ce_sent3_gated_s42"),
        ("K", "checkpoint averaging + sentiment 3 + concat", "k_ckptavg_sent3_concat_s42"),
    ]
    for ident, name, run in ablations:
        m = metric(run, "dev_test")
        if not m:
            continue
        delta = None if base_ref_f1 is None else m["macro_f1"] - base_ref_f1
        lines.append(
            table_row(
                [
                    ident,
                    name,
                    f"**{fmt(m['macro_f1'])}**",
                    fmt(m.get("subj_f1")),
                    fmt(m.get("accuracy")),
                    "—" if delta is None else f"{delta:+.4f}",
                ]
            )
        )
    lines.append("")
    f_f1 = (metric("f_sent3_concat_s42", "dev_test") or {}).get("macro_f1")
    g_f1 = (metric("i1_modernbert_s42", "dev_test") or {}).get("macro_f1")
    lines.append(
        f"The largest single gain comes from focal loss (C vs A: {signed(c_vs_a)}). "
        f"The tuned gated projection changes dev-test Macro-F1 by {signed(g2_vs_c)} "
        f"relative to focal loss alone (G2 = {fmt(g2_f1)}, C = {fmt(c_f1)}), while "
        f"untuned concatenation or gating with projection 128 stays below focal loss "
        f"(F = {fmt(f_f1)}, G = {fmt(g_f1)}). The final configuration keeps focal "
        f"loss and the tuned gated sentiment projection as the frozen proposed design."
    )
    lines.append("")

    lines.append("## 5. Multi-seed stability")
    lines.append("")
    lines.append(
        "| Setting | Dev-test Macro-F1 @ τ (mean ± std) | Dev-test SUBJ-F1 @ τ | Dev-test Macro-F1 @ 0.50 |"
    )
    lines.append("|---|---:|---:|---:|")
    g2_agg = seed_g2.get("aggregate", {})
    if g2_agg:
        g2_at_05 = g2_agg.get("dev_test_macro_f1_at_0.5")
        lines.append(
            table_row(
                [
                    "G2, early stopping on dev, 5 seeds",
                    f"{g2_agg['dev_test_macro_f1']['mean']:.4f} ± {g2_agg['dev_test_macro_f1']['std']:.4f}",
                    f"{g2_agg['dev_test_subj_f1']['mean']:.4f} ± {g2_agg['dev_test_subj_f1']['std']:.4f}",
                    (
                        f"{g2_at_05['mean']:.4f} ± {g2_at_05['std']:.4f}"
                        if g2_at_05
                        else "—"
                    ),
                ]
            )
        )
    final_agg = seed_final.get("aggregate", {})
    if final_agg:
        lines.append(
            table_row(
                [
                    f"Final, train+dev, {final_epochs} epochs, 5 seeds",
                    f"**{final_agg['dev_test_macro_f1']['mean']:.4f} ± {final_agg['dev_test_macro_f1']['std']:.4f}**",
                    f"{final_agg['dev_test_subj_f1']['mean']:.4f} ± {final_agg['dev_test_subj_f1']['std']:.4f}",
                    f"{final_agg['dev_test_macro_f1_at_0.5']['mean']:.4f} ± {final_agg['dev_test_macro_f1_at_0.5']['std']:.4f}",
                ]
            )
        )
    lines.append(
        table_row(
            [
                "Final, 5-seed probability ensemble",
                f"**{fmt(final_dev.get('macro_f1'))}**",
                fmt(final_dev.get("subj_f1")),
                fmt(ensemble_at_05),
            ]
        )
    )
    lines.append("")
    if seed_final.get("runs"):
        lines.append("Per-seed dev-test Macro-F1 of the final configuration:")
        lines.append("")
        lines.append("| Seed | Macro-F1 | SUBJ-F1 |")
        lines.append("|---:|---:|---:|")
        for row in seed_final["runs"]:
            lines.append(
                table_row(
                    [
                        str(row["seed"]),
                        fmt(row["dev_test_macro_f1"]),
                        fmt(row["dev_test_subj_f1"]),
                    ]
                )
            )
        lines.append("")
        ensemble_value = final_dev.get("macro_f1")
        vs_best_text = (
            f"{float(ensemble_value) - seed_best:+.4f}"
            if ensemble_value is not None and seed_best is not None
            else "—"
        )
        total_dev = sum(int(value) for row in cm for value in row)
        lines.append(
            f"The five-seed ensemble reaches {fmt(ensemble_value)} on dev-test at "
            f"τ = {threshold_text}: {signed(ensemble_delta)} versus the mean single "
            f"seed ({fmt(seed_mean)}) and {vs_best_text} versus the best single seed "
            f"({fmt(seed_best)}). Probability averaging compresses the score scale, "
            f"so at a threshold calibrated for single models the ensemble predicts "
            f"{pred_subj} SUBJ sentences out of {total_dev} (gold SUBJ: {gold_subj}). "
            f"It is retained because the protocol prescribes probability averaging "
            f"across five seeds, not because it maximises dev-test Macro-F1."
        )
        lines.append("")
    lines.append("## 6. Five-fold cross-validation on `train + dev` (1,292)")
    lines.append("")
    if cv:
        lines.append(
            "| Fold Macro-F1 @ τ | Fold SUBJ-F1 @ τ | Fold Macro-F1 @ 0.50 | Fold τ | Median τ | OOF Macro-F1 @ Median τ | OOF SUBJ-F1 | OOF ECE | OOF Brier |"
        )
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
        mf = cv["fold_macro_f1_at_tau"]
        sf = cv["fold_subj_f1_at_tau"]
        m05 = cv["fold_macro_f1_at_0.5"]
        oof = cv["oof_metrics_at_median_tau"]
        lines.append(
            table_row(
                [
                    f"{mf['mean']:.4f} ± {mf['std']:.4f}",
                    f"{sf['mean']:.4f} ± {sf['std']:.4f}",
                    f"{m05['mean']:.4f} ± {m05['std']:.4f}",
                    ", ".join(f"{t:.2f}" for t in cv["tau_folds"]),
                    f"**{cv['tau_median']:.2f}**",
                    f"**{oof['macro_f1']:.4f}**",
                    f"{oof['subj_f1']:.4f}",
                    fmt(oof.get("ece")),
                    fmt(oof.get("brier")),
                ]
            )
        )
        lines.append("")
        lines.append(
            f"The global OOF sweep (all 1,292 out-of-fold probabilities at once) "
            f"selects τ = {cv['tau_global_oof']:.2f} and reaches Macro-F1 = "
            f"{cv['oof_metrics_at_global_tau']['macro_f1']:.4f}; the protocol uses "
            f"the median of the five per-fold optima (τ = {cv['tau_median']:.2f}) "
            f"to avoid overfitting a single global sweep."
        )
        lines.append("")

    lines.append("## 7. Final model and official test evaluation")
    lines.append("")
    lines.append(
        "The final configuration is G2 (ModernBERT-base, 3-dim FinBERT sentiment, "
        "gated fusion with projection 16 and gate bias −2, focal loss γ = 2). "
        f"It is trained on `train + dev` for "
        f"{final_epochs if final_epochs is not None else '—'} epochs with five "
        f"seeds; the five probability vectors are averaged and thresholded at "
        f"τ = {threshold_text}."
    )
    lines.append("")
    lines.append(
        "| Split | Macro-F1 | 95% CI | SUBJ-F1 | SUBJ-P | SUBJ-R | OBJ-F1 | Acc | ECE (15 bins) | Brier | Confusion matrix |"
    )
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for split, m in [("dev-test", final_dev), ("test", final_test)]:
        if not m:
            continue
        lines.append(
            table_row(
                [
                    f"`{split}`",
                    f"**{fmt(m.get('macro_f1'))}**",
                    ci_text(m),
                    fmt(m.get("subj_f1")),
                    fmt(m.get("subj_precision")),
                    fmt(m.get("subj_recall")),
                    fmt(m.get("obj_f1")),
                    fmt(m.get("accuracy")),
                    fmt(m.get("ece")),
                    fmt(m.get("brier")),
                    f"`{m.get('confusion_matrix')}`",
                ]
            )
        )
    lines.append("")
    if final_test.get("official_scorer"):
        scorer = final_test["official_scorer"]
        lines.append(
            "Official scorer output on test: "
            + ", ".join(f"{key} = {value:.4f}" for key, value in scorer.items())
            + "."
        )
        lines.append("")
    lines.append(
        f"Reliability on test (10 equal-width confidence bins): ECE = "
        f"{fmt(reliability.get('ece'))}, Brier = {fmt(reliability.get('brier'))}. "
        f"The 15-bin ECE in the metrics file is {fmt(final_test.get('ece'))}; the "
        f"difference is only the binning."
    )
    lines.append("")

    lines.append("## 8. Comparison with the official baseline")
    lines.append("")
    lines.append(
        "| Split | System | Macro-F1 | SUBJ-F1 | Acc | Δ Macro-F1 | 95% CI of Δ | p |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---|---:|")
    for split, base, ours, boot in [
        ("dev-test", base_dev, final_dev, boot_dev),
        ("test", base_test, final_test, boot_test),
    ]:
        lines.append(
            table_row(
                [
                    f"`{split}`",
                    "SBERT + Logistic Regression",
                    fmt(base.get("macro_f1")),
                    fmt(base.get("subj_f1")),
                    fmt(base.get("accuracy")),
                    "—",
                    "—",
                    "—",
                ]
            )
        )
        lines.append(
            table_row(
                [
                    f"`{split}`",
                    "ModernBERT G2, 5-seed ensemble",
                    f"**{fmt(ours.get('macro_f1'))}**",
                    fmt(ours.get("subj_f1")),
                    fmt(ours.get("accuracy")),
                    f"**{boot.get('delta', 0):+.4f}**",
                    f"[{fmt(boot.get('ci_low'))}, {fmt(boot.get('ci_high'))}]",
                    fmt(boot.get("p_value")),
                ]
            )
        )
    lines.append("")
    lines.append(
        "The paired bootstrap resamples sentences and recomputes both systems on "
        "the same resample; it therefore measures the difference on identical data, "
        "not two independent confidence intervals."
    )
    lines.append("")
    if final_test.get("macro_f1") is not None:
        our_f1 = float(final_test["macro_f1"])
        cutoff = 0.7486
        relation = "above" if our_f1 >= cutoff else "below"
        lines.append(
            "For context, the official English leaderboard in the repository README "
            "lists 0.8052 for the top system and 0.5370 for the baseline. The final "
            f"{our_f1:.4f} is {signed(boot_test.get('delta'))} over the baseline "
            f"and {relation} the top-10 cutoff ({cutoff:.4f})."
        )
    lines.append("")

    lines.append("## 9. Error analysis on the official test set")
    lines.append("")
    if errors:
        lines.append(
            f"The ensemble makes {errors.get('errors')} errors on {errors.get('n')} "
            f"test sentences ({errors.get('error_rate', 0) * 100:.1f}%): "
            f"{errors.get('by_type', {}).get('false_positive_SUBJ', 0)} false "
            f"positives (OBJ predicted SUBJ) and "
            f"{errors.get('by_type', {}).get('false_negative_SUBJ', 0)} false "
            f"negatives (SUBJ predicted OBJ)."
        )
        lines.append("")
        lines.append(
            "The 50 most confident errors are listed in "
            "`reports/eng/error_analysis_test.md`; pattern counts are in "
            "`reports/eng/error_patterns_test.md`."
        )
        lines.append("")
        if patterns:
            lines.append("| Pattern | Count | Denominator |")
            lines.append("|---|---:|---:|")
            for label, count, denom in [
                (
                    "False positives (OBJ -> SUBJ)",
                    patterns.get("fp"),
                    patterns.get("n"),
                ),
                (
                    "False negatives (SUBJ -> OBJ)",
                    patterns.get("fn"),
                    patterns.get("n"),
                ),
                (
                    "FP containing a first-person pronoun",
                    patterns.get("fp_first_person"),
                    patterns.get("fp"),
                ),
                (
                    "FP containing a quote mark",
                    patterns.get("fp_quote"),
                    patterns.get("fp"),
                ),
                (
                    "FN containing a quote mark",
                    patterns.get("fn_quote"),
                    patterns.get("fn"),
                ),
                (
                    "FN containing a contrast/hedge cue",
                    patterns.get("fn_hedge"),
                    patterns.get("fn"),
                ),
            ]:
                lines.append(table_row([label, str(count), str(denom)]))
            lines.append("")
            lines.append(
                "The dominant false-positive pattern is first-person experiential "
                f"narration: {patterns.get('fp_first_person', 0)} of "
                f"{patterns.get('fp', 0)} false positives contain a first-person "
                "pronoun, and the highest-confidence errors include passages such as "
                '"I would soothe my loneliness and isolation in the evenings..." and '
                '"My creativity suffocates without it." These read as subjective to a '
                "general annotator but are labeled OBJ in the gold data, which points "
                "either to a narrow journalistic definition of authorial stance or to "
                "annotation noise."
            )
            lines.append("")
            lines.append(
                "Quote-marked reported speech is not the main failure mode: only "
                f"{patterns.get('fp_quote', 0)} of {patterns.get('fp', 0)} false "
                f"positives and {patterns.get('fn_quote', 0)} of "
                f"{patterns.get('fn', 0)} false negatives contain a quote mark, "
                "contrary to the proposal's emphasis on neutral quotes."
            )
            lines.append("")
            lines.append(
                "False negatives are mostly implicit stance: "
                f"{patterns.get('fn_hedge', 0)} of {patterns.get('fn', 0)} contain a "
                "contrast or hedge cue (but, not, however, though, despite), as in "
                '"The chancellor asserts, but can\'t possibly be confident..." and '
                '"HS2 was not a failure because...". The model misses irony and '
                "argumentative framing when no explicit affect word is present."
            )
            lines.append("")

    lines.append("## 10. Deviations and limitations")
    lines.append("")
    lines.append(
        "- `dev-test` served as the internal validation split for the backbone and "
        "ablation study, following the proposal's Table 3.3. It was therefore "
        "observed more than once during development. The official `test` split was "
        "never used for model selection; it is evaluated only after the "
        "configuration and threshold are frozen."
    )
    g2_stats = seed_g2.get("aggregate", {}).get("dev_test_macro_f1", {})
    lines.append(
        "- The proposal specifies five seeds for every configuration. Backbone and "
        "ablation screening here used a single seed (42), which the proposal allows "
        "only as a fallback when time is tight. Seed variance is quantified by the "
        f"five-seed G2 runs ({fmt(g2_stats.get('mean'))} ± {fmt(g2_stats.get('std'))} "
        "dev-test Macro-F1), so differences below roughly 0.03 are not meaningful."
    )
    lines.append(
        "- The proposal asks for the best configuration to be re-run on every "
        "backbone. This was not executed: G2 is reported on ModernBERT only, and the "
        "backbone table uses the common gated architecture."
    )
    lines.append(
        "- The proposal specifies a TSV without header. The released "
        "`scorer/evaluate.py` reads the first line as a header, so the submission "
        "keeps `sentence_id<TAB>label` as its first line; the scorer reports "
        "`The file is properly formatted`."
    )
    if (
        final_epochs is not None
        and cv_epoch_median is not None
        and final_epochs != cv_epoch_median
    ):
        lines.append(
            f"- The final models were trained for {final_epochs} fixed epochs, but "
            f"the current 5-fold CV has median best epoch {cv_epoch_median:g} "
            f"(folds: {', '.join(str(epoch) for epoch in cv_epochs)}). The epoch "
            "count was fixed before the CV was re-run; the mismatch is reported "
            "rather than tuned away on `test`."
        )
    prior_test = load(FINAL / "archive_3epoch_test" / "metrics_test.json")
    if prior_test and prior_test.get("macro_f1") is not None and final_epochs == 6:
        lines.append(
            f"- The earlier 3-epoch variant had already been evaluated on `test` "
            f"before the epoch count was corrected (Macro-F1 "
            f"{fmt(prior_test.get('macro_f1'))}). The 6-epoch variant was selected "
            "on `dev-test` only and then evaluated on `test`; both numbers are kept "
            "so the second evaluation is visible rather than hidden."
        )
    lines.append(
        "- The proposal states 48.1% SUBJ on dev; the released file contains 240/462 "
        "= 51.9%. All experiments use the released labels."
    )
    lines.append(
        "- The proposal specifies AdamW. XLM-R-large used Adafactor because full "
        "AdamW fine-tuning of 561M parameters did not fit 6 GB VRAM; it also used "
        "gradient checkpointing, batch 4 and gradient accumulation 8 (effective "
        "batch 32)."
    )
    if i5_metrics:
        lines.append(
            f"- XLM-R-large ran {i5_epochs if i5_epochs is not None else '—'} epochs "
            f"with early stopping (best epoch {i5_best if i5_best is not None else '—'}); "
            "the other backbones used the same early-stopping schedule (patience 2, "
            "up to 8 epochs)."
        )
    else:
        lines.append(
            "- XLM-R-large did not finish within the practical budget on the 6 GB "
            "GPU and is reported as not completed rather than as a fabricated number."
        )
    lines.append(
        "- The proposal gives two threshold grids: 0.20–0.80 in §3.3.4 and 0.10–0.90 "
        "in §3.5. This implementation uses 0.10–0.90 with step 0.01, as specified in "
        "the English experiment section."
    )
    lines.append(
        "- The proposal's premise that ModernBERT-base beats mDeBERTa-v3-base on "
        "dev-test did not replicate under the common architecture (the prose cites "
        "0.6922 vs 0.6650, while Table 3.3 lists 0.7036 for mDeBERTa). mDeBERTa was "
        "the stronger single backbone here (0.7294 vs 0.7094). The final model is "
        "the frozen ModernBERT G2 variant; the ablation attributes most of the gain "
        "to focal loss, and the gated sentiment projection does not improve dev-test "
        "Macro-F1 at the shared threshold. A five-seed final run of mDeBERTa was not "
        "executed."
    )
    lines.append("")

    lines.append("## 11. Reproducibility")
    lines.append("")
    lines.append("```powershell")
    lines.append("python -m src.eng.cli audit --config configs/eng/base.yaml")
    lines.append("python -m src.eng.cli features --config configs/eng/base.yaml")
    lines.append("python -m src.eng.cli train --config configs/eng/i2_mdeberta.yaml --name i2_mdeberta_s42 --seed 42 --eval-dev-test --override encoder.name=models/mdeberta-v3-base")
    lines.append("python -m src.eng.cli cv --config configs/eng/ablation/g2_sent3_gated_bg2.yaml --name cv_modernbert_best_s42 --seed 42")
    lines.append("python -m src.eng.cli final --config configs/eng/ablation/g2_sent3_gated_bg2.yaml --name final_modernbert_best_s42 --seed 42 --epochs 3 --cv-run artifacts/eng/runs/cv_modernbert_best_s42 --save-model")
    lines.append("$runs = 42..46 | ForEach-Object { \"artifacts/eng/runs/final_modernbert_best_s$_\" }")
    lines.append(
        f"python scripts/ensemble.py --runs $runs --split test --threshold "
        f"{threshold_text} --output artifacts/eng/final/final_modernbert_best_test"
    )
    lines.append("```")
    lines.append("")
    submission_path = FINAL / "task1_mono_english.tsv"
    n_rows = n_subj = n_obj = None
    if submission_path.exists():
        with submission_path.open(encoding="utf-8") as handle:
            body = [
                line.rstrip("\n").split("\t")
                for line in handle
                if line.strip()
            ]
        body = [row for row in body if row and row[0] != "sentence_id"]
        n_rows = len(body)
        n_subj = sum(1 for row in body if len(row) > 1 and row[1].upper() == "SUBJ")
        n_obj = sum(1 for row in body if len(row) > 1 and row[1].upper() == "OBJ")
    lines.append(
        "Official submission file: "
        "`artifacts/eng/final/task1_mono_english.tsv` "
        "(tab-separated `sentence_id` and `label`, header included), zipped as "
        "`artifacts/eng/final/task1_mono_english.zip`. It contains "
        f"{n_rows if n_rows is not None else '—'} predictions in the same order as "
        "`data/english/test_en_unlabeled.tsv` "
        f"({n_subj if n_subj is not None else '—'} SUBJ, "
        f"{n_obj if n_obj is not None else '—'} OBJ)."
    )
    lines.append("")
    lines.append(
        "Notebook: `notebooks/english_pipeline.ipynb` (global Python kernel, "
        "no `.venv`)."
    )
    lines.append("")
    lines.append("## 12. Conclusion")
    lines.append("")
    lines.append(
        f"The tuned ModernBERT G2 ensemble reaches {fmt(final_test.get('macro_f1'))} "
        f"macro-F1 on the official English test, "
        f"{signed(boot_test.get('delta'))} over the SBERT + Logistic Regression "
        f"baseline (95% CI [{fmt(boot_test.get('ci_low'))}, "
        f"{fmt(boot_test.get('ci_high'))}], p = {fmt(boot_test.get('p_value'))}), "
        f"with SUBJ-F1 {fmt(final_test.get('subj_f1'))} versus "
        f"{fmt(base_test.get('subj_f1'))}. The ablation attributes most of the gain "
        f"to focal loss (C vs A: {signed(c_vs_a)}); the gated sentiment projection "
        f"changes dev-test Macro-F1 by {signed(g2_vs_c)} relative to focal loss "
        f"alone. The 5-fold OOF estimate is "
        f"{fmt(cv.get('oof_metrics_at_median_tau', {}).get('macro_f1'))} at "
        f"τ = {threshold_text}. On dev-test the five-seed ensemble is "
        f"{signed(ensemble_delta)} relative to the mean single seed "
        f"({fmt(seed_mean)}); it is retained because the protocol prescribes "
        f"probability averaging, and it reaches {fmt(final_test.get('macro_f1'))} "
        f"on test. The remaining errors are dominated by first-person experiential "
        f"passages labeled OBJ and by implicit stance, not by quote-marked reported "
        f"speech. The official submission is "
        f"`artifacts/eng/final/task1_mono_english.tsv` and its ZIP."
    )
    lines.append("")

    output = REPORTS / "results.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
