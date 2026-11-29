"""Export the English run artifacts into a compact, publishable `outputs_english/` tree.

Reads `artifacts/eng/` (gitignored, machine-local) and writes the small,
reviewable subset that mirrors `outputs_german/`. Absolute paths recorded
inside the metric JSON files are rewritten as repository-relative paths so the
exported files do not leak the author's local directory layout.

Usage:
    python scripts/export_outputs.py
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts" / "eng"
OUT = ROOT / "outputs_english"

BACKBONES = [
    ("I0", "SBERT + Logistic Regression (official baseline)", "baseline"),
    ("I0b", "TF-IDF 1-2 gram + Linear SVM", "baseline_tfidf_svm"),
    ("I1", "ModernBERT-base", "runs/i1_modernbert_s42"),
    ("I2", "mDeBERTa-v3-base", "runs/i2_mdeberta_s42"),
    ("I3", "DeBERTa-v3-base", "runs/i3_deberta_s42"),
    ("I4", "XLM-RoBERTa-base", "runs/i4_xlmr_base_s42"),
    ("I5", "XLM-RoBERTa-large", "runs/i5_xlmr_large_s42"),
    ("I6", "NeoBERT", "runs/i6_neobert_s42"),
]

# Row G (gated fusion, projection 128) is the `base.yaml` architecture, which is
# what `i1_modernbert_s42` trains. There is no separate `g_*` run directory.
ABLATIONS = [
    ("A", "CE, no sentiment", "runs/a_ce_nosent_s42"),
    ("B", "class-weighted CE, no sentiment", "runs/b_weighted_ce_nosent_s42"),
    ("C", "focal loss, no sentiment", "runs/c_focal_nosent_s42"),
    ("E", "sentiment 1-dim + concat", "runs/e_sent1_concat_s42"),
    ("F", "sentiment 3-dim + concat", "runs/f_sent3_concat_s42"),
    ("G", "sentiment 3-dim + gated (proj 128)", "runs/i1_modernbert_s42"),
    ("G2", "sentiment 3-dim + gated (proj 16, gate bias -2)", "runs/g2_sent3_gated_bg2_s42"),
    ("H", "mean pooling", "runs/h_meanpool_s42"),
    ("I", "head+tail 192+64 truncation", "runs/i_headtail_s42"),
    ("J", "class-weighted CE + sentiment 3 + gated", "runs/j_weighted_ce_sent3_gated_s42"),
    ("K", "checkpoint averaging + sentiment 3 + concat", "runs/k_ckptavg_sent3_concat_s42"),
]

SUMMARY_COLUMNS = [
    "Kode",
    "Model",
    "T*",
    "Dev Macro-F1",
    "Dev-Test Macro-F1",
    "Test Macro-F1",
    "Test SUBJ-F1",
    "Test SUBJ-P",
    "Test SUBJ-R",
    "Test Accuracy",
]

ABLATION_COLUMNS = [
    "Kode",
    "Configuration",
    "T*",
    "Dev Macro-F1",
    "Dev-Test Macro-F1",
    "Dev-Test SUBJ-F1",
    "Dev-Test Acc",
    "Delta Macro-F1 vs A",
]


def load_metrics(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8-sig"))


def relativize(value: str) -> str:
    """Rewrite an absolute local path as a repository-relative POSIX path."""
    raw = value.replace("\\", "/")
    lowered = raw.lower()
    marker = "/checkthat-task-1-subjectivity/"
    if marker in lowered:
        return raw[lowered.index(marker) + len(marker):]
    return raw


def sanitize(node):
    if isinstance(node, dict):
        return {key: sanitize(val) for key, val in node.items()}
    if isinstance(node, list):
        return [sanitize(item) for item in node]
    if isinstance(node, str):
        return relativize(node)
    return node


def fmt(value, digits: int = 4) -> str:
    if value is None:
        return ""
    return f"{value:.{digits}f}"


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def copy_tsv(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    # --- summary_results.csv: backbones + final ensemble -------------------
    summary_rows: list[dict] = []
    for code, name, rel in BACKBONES:
        base = ARTIFACTS / rel
        dev = load_metrics(base / "metrics_dev.json") or {}
        dev_test = load_metrics(base / "metrics_dev_test.json") or {}
        test = load_metrics(base / "metrics_test.json") or {}
        summary_rows.append(
            {
                "Kode": code,
                "Model": name,
                "T*": "-",
                "Dev Macro-F1": fmt(dev.get("macro_f1")),
                "Dev-Test Macro-F1": fmt(dev_test.get("macro_f1")),
                "Test Macro-F1": fmt(test.get("macro_f1")),
                "Test SUBJ-F1": fmt(test.get("subj_f1")),
                "Test SUBJ-P": fmt(test.get("subj_precision")),
                "Test SUBJ-R": fmt(test.get("subj_recall")),
                "Test Accuracy": fmt(test.get("accuracy")),
            }
        )

    final_test = load_metrics(ARTIFACTS / "final" / "final_modernbert_best_test" / "metrics_test.json") or {}
    final_dev_test = load_metrics(
        ARTIFACTS / "final" / "final_modernbert_best_dev_test" / "metrics_dev_test.json"
    ) or {}
    summary_rows.append(
        {
            "Kode": "Final",
            "Model": "5-seed ModernBERT ensemble (train+dev, 6 epochs)",
            "T*": fmt(final_test.get("threshold"), 2),
            # `dev` is part of the final training split, so it is not a validation score.
            "Dev Macro-F1": "-",
            "Dev-Test Macro-F1": fmt(final_dev_test.get("macro_f1")),
            "Test Macro-F1": fmt(final_test.get("macro_f1")),
            "Test SUBJ-F1": fmt(final_test.get("subj_f1")),
            "Test SUBJ-P": fmt(final_test.get("subj_precision")),
            "Test SUBJ-R": fmt(final_test.get("subj_recall")),
            "Test Accuracy": fmt(final_test.get("accuracy")),
        }
    )
    write_csv(OUT / "summary_results.csv", SUMMARY_COLUMNS, summary_rows)

    # --- ablation_results.csv --------------------------------------------
    baseline_a = (load_metrics(ARTIFACTS / "runs" / "a_ce_nosent_s42" / "metrics_dev_test.json") or {}).get(
        "macro_f1"
    )
    ablation_rows: list[dict] = []
    for code, name, rel in ABLATIONS:
        base = ARTIFACTS / rel
        dev = load_metrics(base / "metrics_dev.json") or {}
        dev_test = load_metrics(base / "metrics_dev_test.json") or {}
        score = dev_test.get("macro_f1")
        delta = None if score is None or baseline_a is None else score - baseline_a
        ablation_rows.append(
            {
                "Kode": code,
                "Configuration": name,
                "T*": fmt(dev.get("threshold"), 2),
                "Dev Macro-F1": fmt(dev.get("macro_f1")),
                "Dev-Test Macro-F1": fmt(score),
                "Dev-Test SUBJ-F1": fmt(dev_test.get("subj_f1")),
                "Dev-Test Acc": fmt(dev_test.get("accuracy")),
                "Delta Macro-F1 vs A": "" if delta is None else f"{delta:+.4f}",
            }
        )
    write_csv(OUT / "ablation_results.csv", ABLATION_COLUMNS, ablation_rows)

    # --- seed_results.csv -------------------------------------------------
    seed_rows: list[dict] = []
    for seed in (42, 43, 44, 45, 46):
        base = ARTIFACTS / "runs" / f"final_modernbert_best_s{seed}"
        dev_test = load_metrics(base / "metrics_dev_test.json") or {}
        test = load_metrics(base / "metrics_test.json") or {}
        seed_rows.append(
            {
                "Seed": seed,
                "Dev-Test Macro-F1": fmt(dev_test.get("macro_f1")),
                "Dev-Test SUBJ-F1": fmt(dev_test.get("subj_f1")),
                "Test Macro-F1": fmt(test.get("macro_f1")),
                "Test SUBJ-F1": fmt(test.get("subj_f1")),
            }
        )
    write_csv(
        OUT / "seed_results.csv",
        ["Seed", "Dev-Test Macro-F1", "Dev-Test SUBJ-F1", "Test Macro-F1", "Test SUBJ-F1"],
        seed_rows,
    )

    # --- metric JSON, with local paths rewritten --------------------------
    metrics_out = OUT / "metrics"
    metrics_out.mkdir(parents=True, exist_ok=True)
    for src, name in [
        (ARTIFACTS / "final" / "final_modernbert_best_test" / "metrics_test.json", "metrics_test.json"),
        (
            ARTIFACTS / "final" / "final_modernbert_best_dev_test" / "metrics_dev_test.json",
            "metrics_dev_test.json",
        ),
        (ARTIFACTS / "final" / "seed_summary_final.json", "seed_summary_final.json"),
        (ARTIFACTS / "final" / "bootstrap_test_vs_baseline.json", "bootstrap_test_vs_baseline.json"),
        (
            ARTIFACTS / "final" / "bootstrap_dev_test_vs_baseline.json",
            "bootstrap_dev_test_vs_baseline.json",
        ),
    ]:
        data = load_metrics(src)
        if data is None:
            continue
        (metrics_out / name).write_text(
            json.dumps(sanitize(data), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    # --- predictions ------------------------------------------------------
    preds = OUT / "preds"
    copy_tsv(ARTIFACTS / "final" / "task1_mono_english.tsv", preds / "task1_mono_english.tsv")
    copy_tsv(ARTIFACTS / "baseline" / "pred_test.tsv", preds / "task1_mono_english_baseline.tsv")
    copy_tsv(
        ARTIFACTS / "final" / "final_modernbert_best_test" / "pred_test.tsv",
        preds / "task1_mono_english_pred.tsv",
    )

    # --- dev-test predictions, one file per model -------------------------
    dev_test_out = OUT / "dev_test"
    copy_tsv(
        ARTIFACTS / "final" / "final_modernbert_best_dev_test" / "pred_dev_test.tsv",
        dev_test_out / "final_ensemble.tsv",
    )
    for code, _name, rel in BACKBONES:
        if rel.startswith("runs/"):
            copy_tsv(ARTIFACTS / rel / "pred_dev_test.tsv", dev_test_out / f"{code}.tsv")

    # --- probabilities ----------------------------------------------------
    probs = OUT / "probs"
    probs.mkdir(parents=True, exist_ok=True)
    src_probs = ARTIFACTS / "final" / "final_modernbert_best_test" / "test_probs.npy"
    if src_probs.exists():
        shutil.copy2(src_probs, probs / "test_probs.npy")

    # --- submission archive (kept local, see .git/info/exclude) -----------
    src_zip = ARTIFACTS / "final" / "task1_mono_english.zip"
    if src_zip.exists():
        shutil.copy2(src_zip, OUT / "task1_mono_english.zip")

    print(f"Exported to {OUT.relative_to(ROOT)}")
    for path in sorted(OUT.rglob("*")):
        if path.is_file():
            print(f"  {path.relative_to(ROOT)}  ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
