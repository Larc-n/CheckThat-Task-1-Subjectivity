"""Strip executed outputs and local absolute paths from english.ipynb.

The notebook is a thin orchestrator; its run logs live in
`artifacts/eng/notebook_logs/` and the results live in `outputs_english/`.
Keeping stale outputs would publish the author's local directory layout.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "english.ipynb"

HARDCODED = "D:\\\\Vscode\\\\Deep Learning\\\\CheckThat-Task-1-Subjectivity."
GENERIC = "the repository root (the folder that contains src/eng/cli.py)."


def main() -> None:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cleared = 0
    rewritten = 0

    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            if cell.get("outputs") or cell.get("execution_count") is not None:
                cleared += 1
            cell["outputs"] = []
            cell["execution_count"] = None

        source = cell.get("source", [])
        new_source = []
        for line in source:
            if HARDCODED in line:
                line = line.replace(HARDCODED, GENERIC)
                rewritten += 1
            new_source.append(line)
        cell["source"] = new_source

    NOTEBOOK.write_text(
        json.dumps(nb, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"cleared outputs in {cleared} cells, rewrote {rewritten} source lines")


if __name__ == "__main__":
    main()
