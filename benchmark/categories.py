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


# Categories chosen so the task is genuine *value extraction* (a discrete answer
# exists in the gold), which is where an LLM-vs-rule-based comparison is fair.
# The three date types share one LexNLP extractor (get_dates) on purpose: LexNLP
# returns the *same* date bag for all three and cannot tell Agreement from
# Effective from Expiration -- the headline failure this benchmark demonstrates.
# Governing Law has no LexNLP extractor at all.
#
# CUAD's "Cap On Liability" and "Renewal Term" are deliberately excluded: their
# gold answers are clause *sentences*, not values, so neither a money/duration
# extractor nor a "extract the value" LLM prompt is the right task -- scoring them
# as value extraction would be the apples-to-oranges artifact this benchmark avoids.
CATEGORIES: list[Category] = [
    Category(
        "Governing Law",
        "the single governing-law jurisdiction (state and/or country) whose law governs the contract; answer with just the place name",
        "none",
        "text",
    ),
    Category(
        "Agreement Date",
        "the date the contract was signed/executed; if the contract is simply dated (e.g. 'dated as of <date>' or 'made this <date>'), use that date",
        "dates",
        "date",
    ),
    Category(
        "Effective Date",
        "the date the agreement becomes effective; if not separately stated, use the agreement/execution date",
        "dates",
        "date",
    ),
    Category(
        "Expiration Date",
        "the calendar date on which the agreement's initial term expires or terminates, if the contract states one",
        "dates",
        "date",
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


_MONTH_NUM = {m: i + 1 for i, m in enumerate(_MONTHS)}


def _date_keys(s: str) -> set[tuple[int, int | None]]:
    """Extract (year, month) keys from a string, handling ISO (1999-06-21),
    US slash (06/21/1999), and named ('June 21, 1999' / '23rd day of September,
    2016') formats. month is None when only a bare year is present."""
    s = (s or "").lower()
    keys: set[tuple[int, int | None]] = set()
    for y, m, _d in re.findall(r"\b((?:19|20)\d{2})-(\d{1,2})-(\d{1,2})\b", s):
        keys.add((int(y), int(m)))
    for m, _d, y in re.findall(r"\b(\d{1,2})/(\d{1,2})/((?:19|20)\d{2})\b", s):
        if 1 <= int(m) <= 12:
            keys.add((int(y), int(m)))
    for mon, y in re.findall(rf"({_MONTH_RE})\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+((?:19|20)\d{{2}})", s):
        keys.add((int(y), _MONTH_NUM[mon]))
    for y in re.findall(r"\b((?:19|20)\d{2})\b", s):
        if not any(k[0] == int(y) for k in keys):
            keys.add((int(y), None))
    return keys


def _numbers(s: str) -> set[float]:
    out: set[float] = set()
    for raw in re.findall(r"\d[\d,]*(?:\.\d+)?", s or ""):
        try:
            out.add(float(raw.replace(",", "")))
        except ValueError:
            pass
    return out


def match_date(gold: str, pred: str) -> bool:
    """A predicted date hits a gold span when they share a (year, month) key.
    Comparing on year+month -- not year alone -- is what makes the comparison
    honest: LexNLP emits many same-year dates, and crediting all of them on the
    year would inflate it. A key whose month is None matches any same-year key,
    so a gold span that states only a year is still scored. The identical rule
    applies to LexNLP and the LLM."""
    gk, pk = _date_keys(gold), _date_keys(pred)
    if not gk or not pk:
        return False
    for gy, gm in gk:
        for py, pm in pk:
            if gy == py and (gm is None or pm is None or gm == pm):
                return True
    return False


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
