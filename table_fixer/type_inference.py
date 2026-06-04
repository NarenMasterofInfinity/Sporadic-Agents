from __future__ import annotations

import re
from collections import Counter

from .models import CellType

DATE_PATTERNS = (
    re.compile(r"^\d{1,2}[/-]\d{1,2}[/-]\d{2,4}$"),
    re.compile(r"^\d{4}[/-]\d{1,2}[/-]\d{1,2}$"),
    re.compile(r"^(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2},?\s+\d{2,4}$", re.I),
)
MONEY_RE = re.compile(r"^\(?[-+]?\s*[$€£₹]?\s*\d{1,3}(?:,\d{3})*(?:\.\d+)?\)?$")
NUMBER_RE = re.compile(r"^\(?[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:e[-+]?\d+)?\)?$", re.I)
PERCENT_RE = re.compile(r"^\(?[-+]?\d+(?:,\d{3})*(?:\.\d+)?%\)?$")


def normalize_text(value: str) -> str:
    return " ".join((value or "").strip().split())


def infer_cell_type(value: str) -> CellType:
    text = normalize_text(value)
    if not text:
        return CellType.BLANK
    if PERCENT_RE.match(text):
        return CellType.PERCENT
    if any(pattern.match(text) for pattern in DATE_PATTERNS):
        return CellType.DATE
    if MONEY_RE.match(text) and any(symbol in text for symbol in "$€£₹"):
        return CellType.MONEY
    if NUMBER_RE.match(text):
        return CellType.NUMBER
    if contains_multiple_values(text):
        return CellType.MIXED
    return CellType.TEXT


def dominant_type(values: list[str]) -> CellType:
    counts = Counter(infer_cell_type(value).value for value in values if infer_cell_type(value) != CellType.BLANK)
    if not counts:
        return CellType.BLANK
    winner, winner_count = counts.most_common(1)[0]
    nonblank = sum(counts.values())
    if winner_count / max(nonblank, 1) < 0.55:
        return CellType.MIXED
    return CellType(winner)


def is_numeric_type(cell_type: CellType | str) -> bool:
    return str(cell_type) in {CellType.MONEY.value, CellType.NUMBER.value, CellType.PERCENT.value}


def contains_multiple_values(value: str) -> bool:
    text = normalize_text(value)
    if not text:
        return False
    number_like = re.findall(r"[$€£₹]?\(?[-+]?\d[\d,]*(?:\.\d+)?%?\)?", text)
    date_like = [pattern.search(text) for pattern in DATE_PATTERNS]
    separators = bool(re.search(r"\s{2,}|\s+[|;/]\s+|\s+-\s+", text))
    return (len(number_like) >= 2 and separators) or (sum(1 for item in date_like if item) >= 2)


def regex_family(value: str) -> str | None:
    text = normalize_text(value)
    if not text:
        return None
    if PERCENT_RE.match(text):
        return r"number%"
    if any(pattern.match(text) for pattern in DATE_PATTERNS):
        return r"date"
    if MONEY_RE.match(text):
        return r"money_or_number"
    if re.match(r"^[A-Z]{2,}\d+$", text):
        return r"letters+digits"
    if re.match(r"^\d+$", text):
        return r"digits"
    if re.match(r"^[A-Za-z ]+$", text):
        return r"words"
    return None
