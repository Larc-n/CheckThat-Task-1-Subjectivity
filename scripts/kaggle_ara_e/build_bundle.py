#!/usr/bin/env python
"""Build a compact zip bundle for the Kaggle E3/E4/E5 kernel."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INCLUDE = (
    "src",
    "configs",
    "scripts/export_outputs_ara.py",
    "data/arabic",
    "requirements-ara.txt",
    "arabic.ipynb",
    "README.md",
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for item in INCLUDE:
            path = ROOT / item
            if path.is_dir():
                for file in sorted(path.rglob("*")):
                    if file.is_file() and "__pycache__" not in file.parts:
                        archive.write(file, file.relative_to(ROOT))
            elif path.is_file():
                archive.write(path, path.relative_to(ROOT))
            else:
                raise FileNotFoundError(path)
    print(f"wrote {target} ({target.stat().st_size / 1024 / 1024:.1f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
