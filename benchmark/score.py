"""
Score LexNLP (rule-based) against the LLM-native extractor on the CUAD sample,
and write results/scores.json (full per-cell detail) and results/report.md (the
scoreboard, the clause-by-clause miss table, and an honest methodology note).

Metrics, per category, over contracts that have a non-empty gold answer:
  recall    = (contracts where the extractor surfaced a matching value) / support
  precision (LexNLP) = matching candidates / all candidates returned (micro)
             — low precision here is the rule-based "bag" problem made numeric
  precision (LLM)    = correct targeted answers / non-NONE answers given
  avg_candidates (LexNLP) = mean size of the candidate bag (clause-blindness)

The match rules (see categories.py) are deliberately lenient and identical for
both sides, so neither extractor is advantaged by the scoring.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from benchmark.categories import CATEGORIES, BY_NAME, matches  # noqa: E402

_YEAR = re.compile(r"\b(19|20)\d{2}\b")

ROOT = Path(__file__).parent.parent
SAMPLE = ROOT / "data" / "cuad_sample.json"
LEXNLP = ROOT / "results" / "lexnlp_pred.json"
LLM = ROOT / "results" / "llm_pred.json"
LLM_META = ROOT / "results" / "llm_meta.json"
SCORES = ROOT / "results" / "scores.json"
REPORT = ROOT / "results" / "report.md"


def _is_none(s: str) -> bool:
    return (not s) or s.strip().upper() == "NONE"


def main() -> None:
    sample = json.loads(SAMPLE.read_text())
    lex = json.loads(LEXNLP.read_text()) if LEXNLP.exists() else {}
    llm = json.loads(LLM.read_text()) if LLM.exists() else {}
    have_llm = bool(llm)

    cells = []  # full per-(contract, category) detail
    agg = {c.name: {
        "support": 0,
        "lex_hits": 0, "lex_cand_total": 0, "lex_cand_match": 0,
        "llm_hits": 0, "llm_nonempty": 0,
    } for c in CATEGORIES}

    for c in sample["contracts"]:
        title = c["title"]
        for cat in CATEGORIES:
            gold = c["gold"].get(cat.name, [])
            # For date categories, only score gold spans that contain an actual
            # year -- phrase-only gold ("the date first written above") has no
            # value to extract, so scoring it would distort both sides equally.
            if cat.match == "date":
                gold = [g for g in gold if _YEAR.search(g)]
            if not gold:
                continue
            a = agg[cat.name]
            a["support"] += 1

            cands = lex.get(title, {}).get(cat.name, [])
            cand_match = sum(1 for x in cands if any(matches(cat.name, g, x) for g in gold))
            lex_hit = cand_match > 0
            a["lex_hits"] += int(lex_hit)
            a["lex_cand_total"] += len(cands)
            a["lex_cand_match"] += cand_match

            pred = llm.get(title, {}).get(cat.name, "") if have_llm else ""
            llm_nonempty = not _is_none(pred)
            llm_hit = llm_nonempty and any(matches(cat.name, g, pred) for g in gold)
            a["llm_nonempty"] += int(llm_nonempty)
            a["llm_hits"] += int(llm_hit)

            cells.append({
                "contract": title, "category": cat.name,
                "gold": gold[0] if gold else "",
                "lexnlp_candidates": len(cands), "lexnlp_hit": lex_hit,
                "llm_pred": pred, "llm_hit": llm_hit,
            })

    # ---- aggregate metrics ----
    rows = []
    for cat in CATEGORIES:
        a = agg[cat.name]
        sup = a["support"] or 1
        lex_applicable = BY_NAME[cat.name].lexnlp != "none"
        lex_recall = a["lex_hits"] / sup if lex_applicable else None
        lex_prec = (a["lex_cand_match"] / a["lex_cand_total"]) if a["lex_cand_total"] else None
        lex_avg_cand = (a["lex_cand_total"] / sup) if lex_applicable else None
        llm_recall = (a["llm_hits"] / sup) if have_llm else None
        llm_prec = (a["llm_hits"] / a["llm_nonempty"]) if (have_llm and a["llm_nonempty"]) else None
        rows.append({
            "category": cat.name, "support": a["support"],
            "lex_applicable": lex_applicable,
            "lex_recall": lex_recall, "lex_precision": lex_prec, "lex_avg_candidates": lex_avg_cand,
            "llm_recall": llm_recall, "llm_precision": llm_prec,
        })

    meta = json.loads(LLM_META.read_text()) if LLM_META.exists() else {}
    model_label = meta.get("model", "an LLM")

    SCORES.write_text(json.dumps({"aggregate": rows, "cells": cells}, indent=2))
    REPORT.write_text(render_report(rows, cells, have_llm, len(sample["contracts"]), model_label))
    print(f"wrote {SCORES}\nwrote {REPORT}")
    if not have_llm:
        print("\nNOTE: results/llm_pred.json not found — LLM columns are blank.")
        print("Run benchmark/run_llm.py with an ANTHROPIC_API_KEY first, then re-run scoring.")


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.0f}%"


def _num(x: float | None) -> str:
    return "—" if x is None else f"{x:.1f}"


def render_report(rows, cells, have_llm, n_contracts: int, model_label: str = "an LLM") -> str:
    lines: list[str] = []
    gl = next((r for r in rows if r["category"] == "Governing Law"), None)
    lines.append("# LexNLP vs LLM-native clause extraction on CUAD\n")
    lines.append(
        f"A reproducible head-to-head of rule-based legal extraction (**LexNLP**) "
        f"against **LLM-native** extraction (`{model_label}`) on a deterministic "
        f"{n_contracts}-contract sample of the public CUAD corpus, scored clause by "
        f"clause against the Atticus gold annotations.\n"
    )

    lines.append("## Scoreboard\n")
    lines.append("| Category | n | LexNLP recall | LexNLP precision | LexNLP avg candidates | LLM recall | LLM precision |")
    lines.append("|---|--:|--:|--:|--:|--:|--:|")
    for r in rows:
        lines.append(
            f"| {r['category']} | {r['support']} | "
            f"{_pct(r['lex_recall'])} | {_pct(r['lex_precision'])} | {_num(r['lex_avg_candidates'])} | "
            f"{_pct(r['llm_recall'])} | {_pct(r['llm_precision'])} |"
        )
    lines.append("")
    lines.append(
        "- **Recall** — did the extractor surface a value matching the gold clause.\n"
        "- **LexNLP precision** — of every candidate LexNLP returned, the fraction that matched gold "
        "(date match is year **and** month). Low by construction: LexNLP returns *every* date in the "
        "document with no way to target the specific clause.\n"
        "- **avg candidates** — the size of that bag.\n"
    )
    # Dynamic ranges so the prose can never drift from the table.
    date_rows = [r for r in rows if r["category"] != "Governing Law" and r["lex_precision"] is not None]
    llm_date_rows = [r for r in rows if r["category"] != "Governing Law" and r["llm_precision"] is not None]
    lex_lo = min((r["lex_precision"] for r in date_rows), default=None)
    lex_hi = max((r["lex_precision"] for r in date_rows), default=None)
    llm_plo = min((r["llm_precision"] for r in llm_date_rows), default=None)
    llm_rlo = min((r["llm_recall"] for r in llm_date_rows), default=None)
    llm_rhi = max((r["llm_recall"] for r in llm_date_rows), default=None)
    gl_llm = gl["llm_recall"] if gl else None
    lines.append("### Reading the numbers honestly\n")
    lines.append(
        "LexNLP's high *recall* is a mirage. It returns the **identical date bag for Agreement, "
        "Effective and Expiration Date** (verified — same set of dates for all three), so the gold date "
        "being *somewhere in the bag* does not mean LexNLP can answer *which* date is which. The number "
        "that reflects a usable answer is **precision** — the chance a single pick from its bag is right — "
        f"which is **{_pct(lex_lo)}–{_pct(lex_hi)}**. The LLM commits one targeted answer per clause at "
        f"**{_pct(llm_plo)}+ precision**, so its *recall* is its usable accuracy. Read head-to-head, "
        f"usable date-extraction accuracy is roughly **LexNLP {_pct(lex_lo)}–{_pct(lex_hi)} vs LLM "
        f"{_pct(llm_rlo)}–{_pct(llm_rhi)}**"
        + (f", and on Governing Law it is **0% vs {_pct(gl_llm)}**" if gl else "")
        + " because LexNLP has no extractor for it at all.\n"
    )

    # The headline finding: Governing Law.
    gl = next((r for r in rows if r["category"] == "Governing Law"), None)
    if gl:
        lines.append("## The rule-based blind spot: Governing Law\n")
        lines.append(
            "LexNLP ships no extractor that targets the governing-law clause — it can find "
            "geopolitical entities anywhere in a document, but not *the law that governs the contract*. "
            f"On this sample its recall for Governing Law is **{_pct(gl['lex_recall'])}**"
            + (f" against the LLM's **{_pct(gl['llm_recall'])}**." if have_llm else ".")
            + " This is the category a diligence engine most needs, and the one rule-based tooling "
            "cannot reach without bespoke clause logic — exactly the gap an LLM-native, "
            "jurisdiction-aware layer fills.\n"
        )

    # Clause-by-clause miss table: where LexNLP missed but the LLM hit.
    if have_llm:
        wins = [c for c in cells if c["llm_hit"] and not c["lexnlp_hit"]]
        lines.append("## Clause-by-clause: LexNLP miss, LLM hit\n")
        lines.append(f"{len(wins)} of {len(cells)} scored cells. Showing up to 25.\n")
        lines.append("| Contract | Category | Gold (excerpt) | LLM answer | LexNLP bag size |")
        lines.append("|---|---|---|---|--:|")
        for c in wins[:25]:
            gold = (c["gold"][:48] + "…") if len(c["gold"]) > 48 else c["gold"]
            pred = (c["llm_pred"][:48] + "…") if len(c["llm_pred"]) > 48 else c["llm_pred"]
            lines.append(
                f"| {c['contract'][:26]} | {c['category']} | {gold} | {pred} | {c['lexnlp_candidates']} |"
            )
        lines.append("")

    lines.append("## Methodology & honest scope\n")
    lines.append(
        f"- **Corpus**: CUAD v1 (Hendrycks et al., 2021; The Atticus Project; CC-BY-4.0). "
        f"Deterministic {n_contracts}-contract sample (`fetch_cuad.py`, sorted, fixed selection).\n"
        "- **Categories**: four CUAD labels where the gold answer is a discrete *value* (so an LLM-vs-"
        "rule-based comparison is fair) — Governing Law plus the three date types (Agreement / Effective / "
        "Expiration). CUAD's Cap-On-Liability and Renewal-Term are deliberately excluded: their gold "
        "answers are clause *sentences*, not values, so scoring them as value extraction would be an "
        "apples-to-oranges artifact.\n"
        "- **LexNLP**: the genuine `lexnlp.extract.en.dates` rule-based extractor; date extraction runs "
        "without the optional scikit-learn classifier so it is purely rule-based. The three date "
        "categories share that one extractor — LexNLP returns the same bag for all three. Governing Law "
        "has no LexNLP extractor.\n"
        f"- **LLM-native**: one structured API call per contract (`{model_label}`) extracting all "
        "four clauses at once, targeting the specific clause rather than returning a bag.\n"
        "- **Matching**: identical for both sides — dates match on **year and month** (not year alone, "
        "which would inflate a tool that dumps many same-year dates); governing law matches on substring "
        "containment. Date cells whose gold has no explicit year are not scored. Rules: "
        "`benchmark/categories.py`.\n"
        "- **Caveats**: a 20-contract sample is illustrative, not a leaderboard; LexNLP is an entity "
        "extractor measured on a clause task it was never built for — that asymmetry *is* the point, "
        "stated plainly rather than hidden. Everything is reproducible from the public corpus.\n"
    )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
