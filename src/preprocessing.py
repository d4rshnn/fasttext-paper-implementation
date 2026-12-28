"""Small, deterministic text normalization and tokenization helpers."""

from __future__ import annotations

import html
import re
from collections.abc import Iterable

_TAG_RE = re.compile(r"<[^>]+>")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")


def normalize_text(text: str) -> str:
    """Unescape HTML, remove markup, lowercase, and normalize whitespace."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    text = html.unescape(text)
    text = _TAG_RE.sub(" ", text)
    return " ".join(text.lower().split())


def tokenize(text: str) -> list[str]:
    """Tokenize normalized text into alphanumeric words with internal apostrophes."""
    return _TOKEN_RE.findall(normalize_text(text))


def tokenize_many(texts: Iterable[str]) -> list[list[str]]:
    return [tokenize(text) for text in texts]

