"""
Category definitions, LexNLP extractor mapping, and gold-vs-prediction matching.

The honest framing of this benchmark: LexNLP is a rule-based *entity* extractor,
not a clause classifier. It can surface every date / amount / duration in a
document, but it has no notion of "which date is the expiration date". So each
CUAD category is mapped to the LexNLP extractor it can plausibly attempt, scored
as a bag of candidates. Governing Law has no LexNLP extractor that targets it at
all -- that absence is itself one of the headline findings.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Category:
    name: str                 # exact CUAD label
    prompt_hint: str          # what the LLM is asked to extract
    lexnlp: str               # "dates" | "durations" | "money" | "none"
    match: str                # how to compare gold vs predicted: "date" | "numeric" | "text"


# Five CUAD categories chosen so every LexNLP-comparable extractor is exercised,
# plus Governing Law as the rule-based blind spot.
CATEGORIES: list[Category] = [
    Category(
        "Governing Law",
        "the single governing-law jurisdiction (state and/or country) whose law governs the contract",
        "none",
        "text",
    ),
    Category(
        "Effective Date",
        "the date the agreement becomes effective",
        "dates",
        "date",
    ),
    Category(
        "Expiration Date",
        "the date on which the agreement's initial term expires",
        "dates",
        "date",
    ),
    Category(
        "Renewal Term",
        "the length of the renewal term (e.g. 'one year', '12 months')",
        "durations",
        "numeric",
    ),
    Category(
        "Cap On Liability",
        "the monetary cap on liability stated in the contract",
        "money",
        "numeric",
    ),
]

CATEGORY_NAMES = [c.name for c in CATEGORIES]
BY_NAME = {c.name: c for c in CATEGORIES}


# --- normalization + matching ------------------------------------------------

_MONTHS = (
    "january february march april may june july august september october "
    "november december"
).split()
_MONTH_RE = "|".join(_MONTHS)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().lower()


def _year_tokens(s: str) -> set[str]:
    return set(re.findall(r"\b(19|20)\d{2}\b", s or ""))


def _numbers(s: str) -> set[float]:
    out: set[float] = set()
    for raw in re.findall(r"\d[\d,]*(?:\.\d+)?", s or ""):
        try:
            out.add(float(raw.replace(",", "")))
        except ValueError:
            pass
    return out


def match_date(gold: str, pred: str) -> bool:
    """A predicted date 'hits' a gold span if they share a 4-digit year and,
    when both name a month, the same month. Deliberately lenient: CUAD gold
    spans are sentence fragments, so exact ISO equality would understate both
    extractors. The same rule is applied to LexNLP and to the LLM, so the
    comparison stays fair."""
    g, p = _norm(gold), _norm(pred)
    if not g or not p:
        return False
    gy, py = _year_tokens(g), _year_tokens(p)
    if gy and py and not (gy & py):
        return False
    gm = [m for m in _MONTHS if m in g]
    pm = [m for m in _MONTHS if m in p]
    if gm and pm and not (set(gm) & set(pm)):
        return False
    # require at least a shared year, or (no years anywhere) a shared month
    if gy and py:
        return bool(gy & py)
    if gm and pm:
        return bool(set(gm) & set(pm))
    return g in p or p in g


def match_numeric(gold: str, pred: str) -> bool:
    gn, pn = _numbers(gold), _numbers(pred)
    if not gn or not pn:
        # fall back to text containment for durations like "one year"
        return _norm(gold) in _norm(pred) or _norm(pred) in _norm(gold)
    return bool(gn & pn)


def match_text(gold: str, pred: str) -> bool:
    g, p = _norm(gold), _norm(pred)
    if not g or not p:
        return False
    return g in p or p in g


def matches(category: str, gold: str, pred: str) -> bool:
    how = BY_NAME[category].match
    if how == "date":
        return match_date(gold, pred)
    if how == "numeric":
        return match_numeric(gold, pred)
    return match_text(gold, pred)


def category_from_question(question: str) -> str | None:
    """CUAD-QA questions embed the category as: ... related to "<Category>" ..."""
    m = re.search(r'related to "([^"]+)"', question)
    return m.group(1) if m else None
