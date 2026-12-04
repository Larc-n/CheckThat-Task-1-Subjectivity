"""Run the Arabic E3/E4/E5 experiments in one Kaggle GPU session."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/kaggle/working/repo")
ARTIFACTS = Path("/kaggle/temp/ara")
RESULTS = Path("/kaggle/working/results")
RUNS = (
    ("configs/ara/e3_sent.yaml", "e3_sent"),
    ("configs/ara/e4_wce.yaml", "e4_wce"),
    ("configs/ara/e5_focal.yaml", "e5_focal"),
)


def run(command: list[str], env: dict[str, str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=REPO, env=env, check=True)


def find_repo() -> Path:
    candidates = sorted(
        path.parents[1]
        for path in Path("/kaggle/input").rglob("src/ara")
        if path.is_dir()
    )
    if not candidates:
        listing = [str(path) for path in Path("/kaggle/input").rglob("*")][:100]
        raise SystemExit(f"missing repo; /kaggle/input contains: {listing}")
    return candidates[0]


def main() -> int:
    started = time.time()
    source_repo = find_repo()
    print("source repo:", source_repo, flush=True)
    if REPO.exists():
        shutil.rmtree(REPO)
    shutil.copytree(source_repo, REPO)
    subprocess.run(["chmod", "-R", "u+w", str(REPO)], check=True)
    print("repo:", REPO, "files:", sum(1 for _ in REPO.rglob("*")), flush=True)

    import numpy
    import sklearn
    import torch
    import transformers

    print(
        "python", sys.version.split()[0],
        "| torch", torch.__version__,
        "| cuda", torch.cuda.is_available(),
        "| transformers", transformers.__version__,
        "| sklearn", sklearn.__version__,
        "| numpy", numpy.__version__,
        flush=True,
    )
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")

    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO)
    env["PYTHONUTF8"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["HF_HOME"] = "/kaggle/temp/hf_cache"

    python = sys.executable
    smoke_dir = Path("/kaggle/temp/smoke")
    for config, name in RUNS:
        run(
            [
                python, "-m", "src.ara.cli", "train",
                "--config", config,
                "--name", f"smoke_{name}",
                "--output-dir", str(smoke_dir),
                "--folds-to-run", "0",
                "--epochs", "1",
            ],
            env,
        )

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    for config, name in RUNS:
        run(
            [
                python, "-m", "src.ara.cli", "train",
                "--config", config,
                "--name", name,
                "--output-dir", str(ARTIFACTS),
                "--predict-splits", "dev_test,test",
            ],
            env,
        )

    if RESULTS.exists():
        shutil.rmtree(RESULTS)
    RESULTS.mkdir(parents=True)
    for _, name in RUNS:
        source = ARTIFACTS / "runs" / name
        target = RESULTS / "runs" / name
        shutil.copytree(
            source,
            target,
            ignore=shutil.ignore_patterns("checkpoints", "fold*.npz"),
        )
    sentiment = REPO / "data" / "arabic" / "features" / "sentiment"
    if sentiment.exists():
        shutil.copytree(sentiment, RESULTS / "features" / "sentiment")
    manifest = {
        "runs": [name for _, name in RUNS],
        "seconds": round(time.time() - started, 1),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "subject": os.environ.get("KAGGLE_KERNEL_RUN_TYPE", ""),
    }
    (RESULTS / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    shutil.make_archive("/kaggle/working/ara_e_results", "zip", RESULTS)
    print("done in", manifest["seconds"], "seconds", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
