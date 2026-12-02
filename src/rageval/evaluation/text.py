"""Deterministic text normalization and typed fact comparison."""

from __future__ import annotations

import re
import unicodedata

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


def fold(value: str) -> str:
    """Casefold and strip accents, keeping punctuation for date parsing."""
    text = value.casefold().replace("€", " eur ").replace("$", " usd ")
    return "".join(
        character
        for character in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(character)
    )


def normalize_text(value: str) -> str:
    """Reduce a passage to tokens with stable numbers, currency and units."""
    text = fold(value)
    text = re.sub(r"\beuros?\b", "eur", text)
    text = re.sub(r"\bdollars?\b", "usd", text)
    text = re.sub(r"(?<=\d)[.,](?=\d{3}(?!\d))", "", text)
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    for unit, canonical in _UNITS.items():
        text = re.sub(rf"\b{re.escape(unit)}\b", canonical, text)
    return " ".join(_TOKEN.findall(text))


def normalize_date(value: str) -> str:
    """Return an ISO date when the text carries an unambiguous date."""
    text = fold(value)
    numeric = re.search(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b", text)
    if numeric:
        return f"{numeric[3]}-{int(numeric[2]):02d}-{int(numeric[1]):02d}"
    iso = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", text)
    if iso:
        return f"{iso[1]}-{int(iso[2]):02d}-{int(iso[3]):02d}"
    named = re.search(r"\b(\d{1,2})\s+de\s+(\w+)\s+de\s+(\d{4})\b", text)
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
