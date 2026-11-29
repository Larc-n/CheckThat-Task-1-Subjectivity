"""Minimal, label-preserving text cleanup."""

from __future__ import annotations

import re
import unicodedata

import pandas as pd

_HTML_TAG = re.compile(r"<[^>\n]{1,200}>")
_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WHITESPACE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text))
    text = text.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
    text = _HTML_TAG.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _WHITESPACE.sub(" ", text)
    return text.strip()


def add_clean_text(df: pd.DataFrame, source: str = "sentence") -> pd.DataFrame:
    df = df.copy()
    df["text_clean"] = df[source].map(clean_text)
    empty = df["text_clean"].eq("")
    if empty.any():
        raise ValueError(f"{int(empty.sum())} sentences became empty after cleanup")
    return df
