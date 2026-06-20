"""
LexNLP (rule-based) side of the benchmark. Runs in the pinned Python 3.9 venv.

For each contract, runs the LexNLP extractor mapped to each category over the
full text and collects the *bag* of candidate values it surfaces. LexNLP has no
extractor that targets a specific clause (e.g. "the expiration date" vs "a date
somewhere in the document"), so for the date / duration / money categories its
prediction is intentionally the whole bag -- that is the rule-based behaviour the
benchmark is measuring. Governing Law has no LexNLP extractor at all.

Writes: results/lexnlp_pred.json  ->  {title: {category: [candidate strings]}}
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from benchmark.categories import CATEGORIES, BY_NAME  # noqa: E402

ROOT = Path(__file__).parent.parent
SAMPLE = ROOT / "data" / "cuad_sample.json"
OUT = ROOT / "results" / "lexnlp_pred.json"


def extract_dates(text: str) -> list[str]:
    from lexnlp.extract.en.dates import get_dates

    # enable_classifier_check=False keeps date extraction purely rule-based
    # (no scikit-learn date model) -- the rule-based baseline this benchmark is about.
    try:
        return [str(d) for d in get_dates(text, enable_classifier_check=False)]
    except TypeError:
        return [str(d) for d in get_dates(text)]


def extract_durations(text: str) -> list[str]:
    from lexnlp.extract.en.durations import get_durations

    out = []
    for d in get_durations(text):
        out.append(" ".join(str(x) for x in d) if isinstance(d, (tuple, list)) else str(d))
    return out


def extract_money(text: str) -> list[str]:
    from lexnlp.extract.en.money import get_money

    out = []
    for m in get_money(text):
        out.append(" ".join(str(x) for x in m) if isinstance(m, (tuple, list)) else str(m))
    return out


EXTRACTORS = {
    "dates": extract_dates,
    "durations": extract_durations,
    "money": extract_money,
}


def main() -> None:
    sample = json.loads(SAMPLE.read_text())
    preds: dict[str, dict[str, list[str]]] = {}
    for c in sample["contracts"]:
        title, text = c["title"], c["context"]
        preds[title] = {}
        for cat in CATEGORIES:
            if cat.lexnlp == "none":
                preds[title][cat.name] = []  # LexNLP cannot target this clause
                continue
            try:
                cands = EXTRACTORS[cat.lexnlp](text)
            except Exception as e:  # noqa: BLE001
                cands = []
                print(f"  ! {title} / {cat.name}: {type(e).__name__}: {e}")
            # de-duplicate, preserve order, cap to keep the bag readable
            seen, deduped = set(), []
            for x in cands:
                if x not in seen:
                    seen.add(x)
                    deduped.append(x)
            preds[title][cat.name] = deduped[:50]
        print(f"  lexnlp: {title} done")

    OUT.write_text(json.dumps(preds, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
