"""Data loading, auditing, preprocessing, and grouped fold assignment."""

from __future__ import annotations

import csv
import hashlib
import html
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

LABELS = ("OBJ", "SUBJ")
LABEL2ID = {label: index for index, label in enumerate(LABELS)}
ID2LABEL = {index: label for label, index in LABEL2ID.items()}

SPLIT_FILES = {
    "train": "train_ar.tsv",
    "dev": "dev_ar.tsv",
    "dev_test": "dev_test_ar.tsv",
    "test": "test_ar_labeled.tsv",
    "test_unlabeled": "test_ar_unlabeled.tsv",
}

LABELED_SPLITS = ("train", "dev", "dev_test", "test")
EXPECTED_COUNTS = {
    "train": (2446, 1391, 1055),
    "dev": (467, 266, 201),
    "dev_test": (748, 425, 323),
    "test": (1036, 727, 309),
    "test_unlabeled": (1036, None, None),
}

TATWEEL = "\u0640"
DIACRITICS = re.compile(r"[\u064B-\u065F\u0670]")
HTML_TAG = re.compile(r"<[^>]+>")
URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
ZERO_WIDTH = re.compile(r"[\u200B-\u200F\u202A-\u202E\uFEFF]")
WHITESPACE = re.compile(r"\s+")
QUOTE_CHARS = set('"«»“”„‟\'‘’')
ATTRIBUTION = re.compile(
    r"قال|أكد|أعلن|صرح|أشار|ذكر|أوضح|نقل|وفق|بحسب|مصادر|المتحدث|الناطق"
)
ARABIC_INDIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
QUOTE_NORMALISE = str.maketrans(
    {"\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"', "\u00ab": '"', "\u00bb": '"',
     "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'"}
)


def load_tsv(path: str | Path, split: str | None = None) -> list[dict]:
    """Load a TSV with a CSV reader. Labels are optional for unlabeled test."""
    path = Path(path)
    rows: list[dict] = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"sentence_id", "sentence"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path}: expected columns {required}, got {reader.fieldnames}")
        for index, record in enumerate(reader):
            sentence = (record.get("sentence") or "").strip()
            label = (record.get("label") or "").strip() or None
            rows.append(
                {
                    "row_id": f"{split or path.stem}:{index}",
                    "split": split or path.stem,
                    "position": index,
                    "sentence_id": (record.get("sentence_id") or "").strip(),
                    "sentence": sentence,
                    "label": label,
                }
            )
    return rows


def load_splits(data_dir: str | Path) -> dict[str, list[dict]]:
    data_dir = Path(data_dir)
    return {
        split: load_tsv(data_dir / filename, split)
        for split, filename in SPLIT_FILES.items()
    }


def article_id(sentence_id: str) -> str:
    """Recover the source article from a sentence ID.

    MIS_676-eurl_02_015 -> MIS_676
    Almayadeen_10_3     -> Almayadeen_10
    """
    sentence_id = sentence_id.strip()
    if "-" in sentence_id:
        return sentence_id.split("-", 1)[0]
    return sentence_id.rsplit("_", 1)[0]


def preprocess(text: str) -> str:
    """Light, loss-minimising text cleanup. Keeps punctuation and negation."""
    text = html.unescape(text)
    text = HTML_TAG.sub(" ", text)
    text = URL.sub(" ", text)
    text = ZERO_WIDTH.sub("", text)
    text = text.translate(ARABIC_INDIC_DIGITS)
    text = text.replace(TATWEEL, "")
    text = WHITESPACE.sub(" ", text)
    return text.strip()


def normalise_quotes(text: str) -> str:
    """Normalise quote glyphs for feature extraction only, not for the encoder."""
    return text.translate(QUOTE_NORMALISE)


def normalise_for_dedup(text: str) -> str:
    """Aggressive normalisation used only to detect near-duplicate sentences."""
    text = text.replace(TATWEEL, "")
    text = DIACRITICS.sub("", text)
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = WHITESPACE.sub(" ", text)
    return text.strip()


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_checksums(readme: str | Path) -> dict[str, str]:
    pattern = re.compile(r"([0-9a-f]{64})\s+(\S+\.tsv)")
    checksums: dict[str, str] = {}
    for line in Path(readme).read_text(encoding="utf-8").splitlines():
        match = pattern.search(line)
        if match:
            checksums[match.group(2)] = match.group(1)
    return checksums


def _duplicate_report(rows: Iterable[dict], key_fn) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[key_fn(row)].append(row)
    report = []
    for key, group in groups.items():
        if len(group) < 2:
            continue
        report.append(
            {
                "key": key,
                "rows": [
                    {
                        "row_id": row["row_id"],
                        "split": row["split"],
                        "sentence_id": row["sentence_id"],
                        "label": row["label"],
                    }
                    for row in group
                ],
                "labels": sorted({row["label"] for row in group if row["label"]}),
                "same_article": len({article_id(row["sentence_id"]) for row in group}) == 1,
            }
        )
    return report


def audit(data_dir: str | Path) -> dict:
    data_dir = Path(data_dir)
    splits = load_splits(data_dir)
    checksums = read_checksums(data_dir / "README.md")

    checksum_rows = {}
    for filename, expected in checksums.items():
        actual = sha256_file(data_dir / filename)
        checksum_rows[filename] = {"expected": expected, "actual": actual, "ok": actual == expected}

    counts = {}
    for split, rows in splits.items():
        labels = Counter(row["label"] for row in rows if row["label"])
        counts[split] = {
            "rows": len(rows),
            "OBJ": labels.get("OBJ", 0),
            "SUBJ": labels.get("SUBJ", 0),
            "empty_sentences": sum(1 for row in rows if not row["sentence"]),
            "nonunique_sentence_ids": sum(
                1 for count in Counter(row["sentence_id"] for row in rows).values() if count > 1
            ),
        }

    labeled_rows = [row for split in LABELED_SPLITS for row in splits[split]]
    raw_duplicates = _duplicate_report(labeled_rows, lambda row: row["sentence"])
    normalized_duplicates = _duplicate_report(
        labeled_rows, lambda row: normalise_for_dedup(row["sentence"])
    )
    conflicting = [group for group in normalized_duplicates if len(group["labels"]) > 1]
    same_article = all(group["same_article"] for group in normalized_duplicates)

    articles = {
        split: {article_id(row["sentence_id"]) for row in splits[split]}
        for split in ("train", "dev", "dev_test", "test")
    }
    overlap = {
        split: {
            "articles": len(articles[split]),
            "shared_with_train": len(articles[split] & articles["train"]),
            "share": (
                len(articles[split] & articles["train"]) / len(articles[split])
                if articles[split]
                else 0.0
            ),
        }
        for split in ("dev", "dev_test", "test")
    }

    quote_rates = {}
    for split in LABELED_SPLITS:
        rows = splits[split]
        quote = sum(1 for row in rows if any(char in QUOTE_CHARS for char in row["sentence"]))
        attribution = sum(1 for row in rows if ATTRIBUTION.search(row["sentence"]))
        either = sum(
            1
            for row in rows
            if any(char in QUOTE_CHARS for char in row["sentence"])
            or ATTRIBUTION.search(row["sentence"])
        )
        quote_rates[split] = {
            "quote": quote / len(rows),
            "attribution": attribution / len(rows),
            "quote_or_attribution": either / len(rows),
        }

    checks = {
        "checksums_ok": all(item["ok"] for item in checksum_rows.values()),
        "counts_ok": all(
            counts[split]["rows"] == expected[0]
            and (expected[1] is None or counts[split]["OBJ"] == expected[1])
            and (expected[2] is None or counts[split]["SUBJ"] == expected[2])
            for split, expected in EXPECTED_COUNTS.items()
        ),
        "labels_ok": all(
            row["label"] in LABEL2ID
            for split in LABELED_SPLITS
            for row in splits[split]
        ),
        "no_empty_sentences": all(counts[split]["empty_sentences"] == 0 for split in counts),
        "raw_exact_duplicates": len(raw_duplicates),
        "normalised_duplicate_groups": len(normalized_duplicates),
        "normalised_conflicting_groups": len(conflicting),
        "normalised_duplicates_same_article": same_article,
        "test_one_sentence_per_article": len(articles["test"]) == len(splits["test"]),
    }
    checks["ok"] = (
        checks["checksums_ok"]
        and checks["counts_ok"]
        and checks["labels_ok"]
        and checks["no_empty_sentences"]
        and checks["raw_exact_duplicates"] == 0
    )

    return {
        "data_dir": str(data_dir),
        "checks": checks,
        "checksums": checksum_rows,
        "counts": counts,
        "article_overlap": overlap,
        "quote_rates": quote_rates,
        "normalised_duplicates": normalized_duplicates,
    }


def assign_folds(
    rows: list[dict], n_splits: int = 5, seed: int = 42
) -> np.ndarray:
    """Article-grouped, class-stratified fold assignment."""
    if len(rows) < n_splits:
        raise ValueError("not enough rows for the requested folds")
    groups = np.array([article_id(row["sentence_id"]) for row in rows])
    labels = np.array([LABEL2ID[row["label"]] for row in rows])
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.full(len(rows), -1, dtype=int)
    for fold, (_, validation) in enumerate(splitter.split(rows, labels, groups)):
        folds[validation] = fold
    if (folds < 0).any():
        raise RuntimeError("fold assignment left rows unassigned")
    return folds


def fold_summary(rows: list[dict], folds: np.ndarray) -> list[dict]:
    summary = []
    for fold in sorted(set(folds.tolist())):
        index = np.where(folds == fold)[0]
        labels = Counter(rows[i]["label"] for i in index)
        groups = {article_id(rows[i]["sentence_id"]) for i in index}
        summary.append(
            {
                "fold": int(fold),
                "rows": int(len(index)),
                "OBJ": int(labels.get("OBJ", 0)),
                "SUBJ": int(labels.get("SUBJ", 0)),
                "articles": len(groups),
            }
        )
    return summary


def write_fold_csv(rows: list[dict], folds: np.ndarray, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["row_id", "split", "position", "sentence_id", "label", "article_id", "fold"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row, fold in zip(rows, folds):
            writer.writerow({**{key: row[key] for key in fieldnames if key in row},
                             "article_id": article_id(row["sentence_id"]),
                             "fold": int(fold)})


def read_fold_csv(path: str | Path, data_dir: str | Path) -> tuple[list[dict], np.ndarray]:
    """Read folds, then attach full sentences from the source TSV files."""
    data_dir = Path(data_dir)
    splits = load_splits(data_dir)
    rows = []
    folds = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for record in csv.DictReader(handle, delimiter="\t"):
            row = splits[record["split"]][int(record["position"])]
            if row["row_id"] != record["row_id"]:
                raise ValueError(f"fold row mismatch: {row['row_id']} != {record['row_id']}")
            rows.append(row)
            folds.append(int(record["fold"]))
    return rows, np.array(folds, dtype=int)
