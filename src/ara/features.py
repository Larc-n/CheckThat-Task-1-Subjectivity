"""Lexical, POS, and cue features for the gated branch.

The transformer sees lightly cleaned text. The lexical branch sees a more
aggressive Arabic normalisation, plus a 17-tag Universal Dependencies POS
distribution and a small stance-cue lexicon.
"""

from __future__ import annotations

import csv
import html
import re
from collections import Counter
from pathlib import Path

import numpy as np

from .data import QUOTE_CHARS, WHITESPACE, load_splits, preprocess

UD_TAGS = (
    "ADJ",
    "ADP",
    "ADV",
    "AUX",
    "CCONJ",
    "DET",
    "INTJ",
    "NOUN",
    "NUM",
    "PART",
    "PRON",
    "PROPN",
    "PUNCT",
    "SCONJ",
    "SYM",
    "VERB",
    "X",
)

DIACRITICS = re.compile(r"[\u064B-\u065F\u0670]")
TATWEEL = "\u0640"
LAM_ALEF = str.maketrans({"\uFEFB": "لا", "\uFEF7": "لا", "\uFEF5": "لا", "\uFEF9": "لا"})
QUESTION_WORDS = re.compile(r"(?:^|\s)(?:هل|ألم|كيف|لماذا|ماذا|متى|أين|أي)(?:\s|$)")
ATTRIBUTION = re.compile(
    r"قال|أكد|أعلن|صرح|أشار|ذكر|أوضح|نقل|وفق|بحسب|مصادر|المتحدث|الناطق|زعم|نفى|شدد"
)
NEGATION = re.compile(r"(?:^|\s)(?:لا|لم|لن|ليس|غير|دون|ما)(?:\s|$)")
HEDGING = re.compile(r"(?:^|\s)(?:قد|لعل|ربما|إن|أن|يبدو|يمكن)(?:\s|$)")
ELATIVE = re.compile(r"(?:^|\s)(?:ال)?أ[\u0621-\u064A]{3,4}(?:\s|$)")

CUE_NAMES = (
    "attribution_rate",
    "negation_rate",
    "hedging_rate",
    "question_rate",
    "elative_rate",
    "quote_rate",
    "question_mark_rate",
    "exclamation_rate",
    "comma_rate",
    "log_tokens",
    "log_chars",
)


def lexical_normalise(text: str) -> str:
    """Aggressive normalisation used only by the lexical branch."""
    text = html.unescape(text)
    text = DIACRITICS.sub("", text)
    text = text.replace(TATWEEL, "")
    text = text.translate(LAM_ALEF)
    text = re.sub("[أإآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = text.translate(
        str.maketrans({"«": '"', "»": '"', "“": '"', "”": '"', "„": '"', "‘": "'", "’": "'"})
    )
    return WHITESPACE.sub(" ", text).strip()


def _rate(pattern: re.Pattern, text: str, tokens: int) -> float:
    return len(pattern.findall(text)) / max(tokens, 1)


def cue_vector(text: str) -> np.ndarray:
    normalised = lexical_normalise(text)
    tokens = normalised.split()
    n = len(tokens)
    quotes = sum(1 for char in normalised if char in QUOTE_CHARS)
    values = (
        _rate(ATTRIBUTION, normalised, n),
        _rate(NEGATION, normalised, n),
        _rate(HEDGING, normalised, n),
        _rate(QUESTION_WORDS, normalised, n),
        _rate(ELATIVE, normalised, n),
        quotes / max(len(normalised), 1),
        normalised.count("؟") / max(n, 1),
        normalised.count("!") / max(n, 1),
        normalised.count("،") / max(n, 1),
        float(np.log1p(n)),
        float(np.log1p(len(normalised))),
    )
    return np.asarray(values, dtype=np.float32)


def cue_matrix(rows: list[dict]) -> np.ndarray:
    return np.vstack([cue_vector(row["sentence"]) for row in rows]).astype(np.float32)


def build_pos_cache(data_dir: str | Path, path: str | Path) -> None:
    """Tag every sentence once with CAMeL Tools CALIMA and cache 17 UD rates."""
    from camel_tools.disambig.mle import MLEDisambiguator
    from camel_tools.tagger.default import DefaultTagger
    from camel_tools.tokenizers.word import simple_word_tokenize

    tagger = DefaultTagger(MLEDisambiguator.pretrained("calima-msa-r13"), "ud")
    splits = load_splits(data_dir)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["row_id", *UD_TAGS])
        for split_rows in splits.values():
            for row in split_rows:
                tokens = simple_word_tokenize(preprocess(row["sentence"]))
                counts: Counter[str] = Counter()
                for tag in tagger.tag(tokens):
                    for part in (tag or "X").split("+"):
                        counts[part if part in UD_TAGS else "X"] += 1
                total = sum(counts.values())
                writer.writerow(
                    [row["row_id"], *[f"{counts[tag] / total:.6f}" if total else "0" for tag in UD_TAGS]]
                )


def load_pos_cache(path: str | Path, row_ids: list[str]) -> np.ndarray:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"POS cache not found: {path}")
    table: dict[str, list[str]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for record in reader:
            table[record["row_id"]] = [record[tag] for tag in UD_TAGS]
    missing = [row_id for row_id in row_ids if row_id not in table]
    if missing:
        raise KeyError(f"POS cache misses {len(missing)} rows, first: {missing[0]}")
    return np.asarray(
        [[float(value) for value in table[row_id]] for row_id in row_ids], dtype=np.float32
    )


def build_extra_matrix(
    tfidf,
    texts: list[str],
    pos: np.ndarray,
    cues: np.ndarray,
) -> np.ndarray:
    """Dense lexical block: TF-IDF projection input, POS rates, and cue rates."""
    sparse = tfidf.transform(texts)
    dense = sparse.toarray().astype(np.float32)
    return np.hstack([dense, pos, cues]).astype(np.float32)
