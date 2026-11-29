"""Result collection and markdown reporting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def collect_metrics(root: str | Path) -> list[dict[str, Any]]:
    root = Path(root)
    rows: list[dict[str, Any]] = []
    for path in sorted(root.glob("**/metrics_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        rows.append(
            {
                "run": path.parent.name,
                "split": data.get("split", path.stem.replace("metrics_", "")),
                "threshold": data.get("threshold"),
                "macro_f1": data.get("macro_f1"),
                "subj_f1": data.get("subj_f1"),
                "accuracy": data.get("accuracy"),
                "ece": data.get("ece"),
                "brier": data.get("brier"),
                "ci_low": (data.get("bootstrap") or {}).get("ci_low"),
                "ci_high": (data.get("bootstrap") or {}).get("ci_high"),
                "n": data.get("n"),
            }
        )
    return rows


def _format(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_markdown_report(
    rows: list[dict[str, Any]],
    path: str | Path,
    title: str = "English results",
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {title}", ""]
    lines.append(
        "| Run | Split | τ | Macro-F1 | 95% CI | SUBJ-F1 | Acc | ECE | Brier | n |"
    )
    lines.append("|---|---|---:|---:|---|---:|---:|---:|---:|---:|")
    for row in rows:
        ci = (
            f"{_format(row['ci_low'])}–{_format(row['ci_high'])}"
            if row.get("ci_low") is not None
            else "—"
        )
        lines.append(
            "| {run} | {split} | {tau} | {mf1} | {ci} | {sf1} | {acc} | {ece} | {brier} | {n} |".format(
                run=row["run"],
                split=row["split"],
                tau=_format(row.get("threshold"), 2),
                mf1=_format(row.get("macro_f1")),
                ci=ci,
                sf1=_format(row.get("subj_f1")),
                acc=_format(row.get("accuracy")),
                ece=_format(row.get("ece")),
                brier=_format(row.get("brier")),
                n=_format(row.get("n"), 0),
            )
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
