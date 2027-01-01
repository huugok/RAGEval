"""Deterministic text normalization for chunking-independent span matching."""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_UNITS = {
    "dia": "day",
    "dias": "day",
    "d": "day",
    "day": "day",
    "days": "day",
    "semana": "week",
    "semanas": "week",
    "week": "week",
    "weeks": "week",
    "mes": "month",
    "meses": "month",
    "mo": "month",
    "month": "month",
    "months": "month",
    "ano": "year",
    "anos": "year",
    "year": "year",
    "years": "year",
    "hora": "hour",
    "horas": "hour",
    "h": "hour",
    "hour": "hour",
    "hours": "hour",
}
_RE_EUROS = re.compile(r"\beuros?\b")
_RE_DOLLARS = re.compile(r"\bdollars?\b")
_RE_THOUSANDS = re.compile(r"(?<=\d)[.,](?=\d{3}(?!\d))")
_RE_DECIMAL = re.compile(r"(?<=\d),(?=\d)")
_RE_UNITS = re.compile(
    r"\b(" + "|".join(re.escape(unit) for unit in sorted(_UNITS, key=len, reverse=True)) + r")\b"
)


@lru_cache(maxsize=8192)
def fold(value: str) -> str:
    """Casefold and strip accents while normalizing currency symbols."""
    text = value.casefold().replace("€", " eur ").replace("$", " usd ")
    if text.isascii():
        return text
    return "".join(
        character
        for character in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(character)
    )


@lru_cache(maxsize=8192)
def normalize_text(value: str) -> str:
    """Reduce a passage to comparable normalized tokens."""
    text = fold(value)
    text = _RE_EUROS.sub("eur", text)
    text = _RE_DOLLARS.sub("usd", text)
    text = _RE_THOUSANDS.sub("", text)
    text = _RE_DECIMAL.sub(".", text)
    text = _RE_UNITS.sub(lambda match: _UNITS[match.group(0)], text)
    return " ".join(_TOKEN.findall(text))
