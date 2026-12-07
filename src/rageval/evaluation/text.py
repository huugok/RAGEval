"""Deterministic text normalization and typed fact comparison."""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from rageval.evaluation.datasets import RequiredFact

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_MONTHS = {
    "enero": 1,
    "febrero": 2,
    "marzo": 3,
    "abril": 4,
    "mayo": 5,
    "junio": 6,
    "julio": 7,
    "agosto": 8,
    "septiembre": 9,
    "octubre": 10,
    "noviembre": 11,
    "diciembre": 12,
}
_UNITS = {
    "día": "day",
    "dias": "day",
    "días": "day",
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
    "año": "year",
    "anos": "year",
    "años": "year",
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
    r"\b(" + "|".join(re.escape(u) for u in sorted(_UNITS, key=len, reverse=True)) + r")\b"
)
_RE_DATE_NUM = re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b")
_RE_DATE_ISO = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_RE_DATE_NAMED = re.compile(r"\b(\d{1,2})\s+de\s+(\w+)\s+de\s+(\d{4})\b")


@lru_cache(maxsize=8192)
def fold(value: str) -> str:
    """Casefold and strip accents, keeping punctuation for date parsing."""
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
    """Reduce a passage to tokens with stable numbers, currency and units."""
    text = fold(value)
    text = _RE_EUROS.sub("eur", text)
    text = _RE_DOLLARS.sub("usd", text)
    text = _RE_THOUSANDS.sub("", text)
    text = _RE_DECIMAL.sub(".", text)
    text = _RE_UNITS.sub(lambda match: _UNITS[match.group(0)], text)
    return " ".join(_TOKEN.findall(text))


def normalize_date(value: str) -> str:
    """Return an ISO date when the text carries an unambiguous date."""
    text = fold(value)
    numeric = _RE_DATE_NUM.search(text)
    if numeric:
        return f"{numeric[3]}-{int(numeric[2]):02d}-{int(numeric[1]):02d}"
    iso = _RE_DATE_ISO.search(text)
    if iso:
        return f"{iso[1]}-{int(iso[2]):02d}-{int(iso[3]):02d}"
    named = _RE_DATE_NAMED.search(text)
    if named and named[2] in _MONTHS:
        return f"{named[3]}-{_MONTHS[named[2]]:02d}-{int(named[1]):02d}"
    return normalize_text(value)


def _numbers(text: str) -> list[tuple[float, str]]:
    tokens = normalize_text(text).split()
    results: list[tuple[float, str]] = []
    for index, token in enumerate(tokens):
        try:
            value = float(token)
        except ValueError:
            continue
        unit = tokens[index + 1] if index + 1 < len(tokens) else ""
        results.append((value, unit))
    return results


def amounts(text: str) -> list[tuple[float, str]]:
    return [(value, unit) for value, unit in _numbers(text) if unit in {"eur", "usd"}]


def durations(text: str) -> list[tuple[float, str]]:
    units = {"day", "week", "month", "year", "hour"}
    return [(value, unit) for value, unit in _numbers(text) if unit in units]


def _matches_many(expected: tuple[float, str], candidates: list[tuple[float, str]]) -> bool:
    value, unit = expected
    return any(
        abs(candidate_value - value) < 1e-9 and (not unit or candidate_unit == unit)
        for candidate_value, candidate_unit in candidates
    )


def fact_matches(fact: RequiredFact, text: str) -> bool:
    """Compare one typed fact against a whole answer or passage."""
    if fact.kind == "amount":
        expected = amounts(fact.text)
        return bool(expected) and any(_matches_many(item, amounts(text)) for item in expected)
    if fact.kind == "duration":
        expected = durations(fact.text)
        return bool(expected) and any(_matches_many(item, durations(text)) for item in expected)
    if fact.kind == "date":
        expected_date = normalize_date(fact.text)
        return expected_date in normalize_date(text)
    return normalize_text(fact.text) in normalize_text(text)
