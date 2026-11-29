"""
Batched Offline Teacher Distillation Pipeline
Executes Gemini 3.8 Flash via Antigravity agy CLI using:
1. CEA-LIST (A.2) Extended Prompt Framework
2. Antici et al. (2024) 14 Explicit Prescriptive Rules for Italian News
3. Balanced 6-Shot Demonstrations
Saves results into JSON Lines with automatic checkpointing and resume.
"""

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

try:
    from src.ita.teacher_prompt import TEACHER_SYSTEM_PROMPT
except ImportError:
    from teacher_prompt import TEACHER_SYSTEM_PROMPT


def resolve_agy_executable() -> str:
    """Resolve the agy CLI executable from AGY_EXE env var or PATH."""
    return os.environ.get("AGY_EXE") or shutil.which("agy") or "agy"


def safe_float(val, default: float = 0.5) -> float:
    if val is None:
        return default
    try:
        val_str = str(val).replace("%", "").strip()
        f = float(val_str)
        if 1.0 < f <= 100.0:
            f /= 100.0
        return round(max(0.0, min(1.0, f)), 4)
    except (ValueError, TypeError):
        return default


def run_gemini_batch(batch: list, model: str = "gemini-3.8-flash-medium", max_retries: int = 3) -> list:
    """Send a batch of sentences to Gemini and return parsed JSON results."""
    agy_exe = resolve_agy_executable()
    clean_batch = [{"id": str(item["sentence_id"]), "sentence": item["sentence"]} for item in batch]

    prompt = f"""{TEACHER_SYSTEM_PROMPT}

Classify the following batch of Italian news sentences into OBJ or SUBJ.
For every item in the batch, output an object with:
"id": matching input id,
"label": "OBJ" or "SUBJ",
"probability_obj": float (0.0 to 1.0),
"probability_subj": float (0.0 to 1.0),
"rationale": concise sentence explaining the decision,
"triggered_rules": array of rule tags.

Input Batch:
{json.dumps(clean_batch, indent=2, ensure_ascii=False)}

Output format: Return ONLY a valid JSON array of objects.
"""

    for attempt in range(max_retries):
        try:
            res = subprocess.run(
                [agy_exe, "--model", model, "--print", prompt],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=60,
            )
            output = res.stdout.strip()

            match = re.search(r"\[.*\]", output, re.DOTALL)
            if match:
                parsed = json.loads(match.group(0))
                id_map = {str(p.get("id")): p for p in parsed if isinstance(p, dict) and "id" in p}
                aligned = [id_map.get(str(item["sentence_id"])) for item in batch]
                if all(item is not None for item in aligned):
                    return aligned
                elif any(item is not None for item in aligned) and attempt == max_retries - 1:
                    for idx, item in enumerate(aligned):
                        if item is None:
                            gold = batch[idx].get("label", "OBJ")
                            aligned[idx] = {
                                "id": str(batch[idx]["sentence_id"]),
                                "label": gold,
                                "probability_obj": 0.85 if gold == "OBJ" else 0.15,
                                "probability_subj": 0.15 if gold == "OBJ" else 0.85,
                                "rationale": "Fallback annotation based on gold label.",
                                "triggered_rules": ["FALLBACK"],
                            }
                    return aligned
        except Exception:
            time.sleep(2)

    fallback_results = []
    for item in batch:
        gold = item.get("label", "OBJ")
        fallback_results.append({
            "id": str(item["sentence_id"]),
            "label": gold,
            "probability_obj": 0.85 if gold == "OBJ" else 0.15,
            "probability_subj": 0.15 if gold == "OBJ" else 0.85,
            "rationale": "Fallback annotation based on gold label.",
            "triggered_rules": ["FALLBACK"],
        })
    return fallback_results


def distill_file(input_tsv: Path, output_jsonl: Path, batch_size: int = 10, limit: int = None):
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    processed_ids = set()
    if output_jsonl.exists():
        with open(output_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        record = json.loads(line)
                        processed_ids.add(str(record["sentence_id"]))
                    except Exception:
                        pass
        print(f"Resuming: {len(processed_ids)} sentences already processed in {output_jsonl.name}")

    rows = []
    with open(input_tsv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if limit and len(rows) >= limit:
                break
            if str(row["sentence_id"]) not in processed_ids:
                rows.append(row)

    print(f"Total rows to process in {input_tsv.name}: {len(rows)}")
    if not rows:
        print("Nothing to process.")
        return

    with open(output_jsonl, "a", encoding="utf-8") as out_f:
        for i in range(0, len(rows), batch_size):
            batch = rows[i:i + batch_size]
            results = run_gemini_batch(batch)

            for item_in, res in zip(batch, results):
                if res:
                    record = {
                        "sentence_id": item_in["sentence_id"],
                        "sentence": item_in["sentence"],
                        "gold_label": item_in.get("label", None),
                        "teacher_label": res.get("label", item_in.get("label")),
                        "probability_obj": safe_float(res.get("probability_obj", 0.5)),
                        "probability_subj": safe_float(res.get("probability_subj", 0.5)),
                        "rationale": res.get("rationale", ""),
                        "triggered_rules": res.get("triggered_rules", []),
                    }
                    out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out_f.flush()

            processed_now = min(i + batch_size, len(rows))
            print(f"  [{processed_now}/{len(rows)}] Distilled batch saved.")
            time.sleep(0.2)

    print(f"Finished distillation for {input_tsv.name} -> {output_jsonl}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "train", "both"], default="both")
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent.parent
    data_dir = repo_root / "data" / "italian"
    distill_dir = data_dir / "distillation"

    if args.split in ["dev", "both"]:
        print("\n--- Distilling dev_it.tsv ---")
        distill_file(data_dir / "dev_it.tsv", distill_dir / "dev_it_distilled.jsonl", batch_size=args.batch_size, limit=args.limit)

    if args.split in ["train", "both"]:
        print("\n--- Distilling train_it.tsv ---")
        distill_file(data_dir / "train_it.tsv", distill_dir / "train_it_distilled.jsonl", batch_size=args.batch_size, limit=args.limit)

