"""
Build a reproducible benchmark sample from the public CUAD corpus.

CUAD (Contract Understanding Atticus Dataset, Hendrycks et al. 2021) is 510
commercial contracts annotated for 41 clause categories by The Atticus Project,
released CC-BY-4.0. This script loads the public SQuAD-style corpus and writes a
small, deterministic sample in this project's own schema:

  data/cuad_sample.json
  {
    "categories": ["Governing Law", ...],
    "contracts": [
      {"title": "...", "context": "<full contract text>",
       "gold": {"Governing Law": ["New York"], "Effective Date": [...], ...}}
    ]
  }

Source resolution order (first that works):
  1. A local CUAD_v1.json (the canonical SQuAD-format release).
  2. The HuggingFace dataset `theatticusproject/cuad-qa`.

Sampling is deterministic (sorted titles, fixed count) so the run reproduces.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from benchmark.categories import CATEGORY_NAMES, category_from_question  # noqa: E402

OUT = Path(__file__).parent / "data" / "cuad_sample.json"
N_CONTRACTS = int(os.environ.get("CUAD_N", "20"))
TARGET = set(CATEGORY_NAMES)


def _from_squad(path: Path) -> dict[str, dict]:
    """Parse the canonical CUAD_v1.json (SQuAD format)."""
    data = json.loads(path.read_text())["data"]
    contracts: dict[str, dict] = {}
    for entry in data:
        title = entry["title"]
        para = entry["paragraphs"][0]
        context = para["context"]
        gold: dict[str, list[str]] = {c: [] for c in TARGET}
        for qa in para["qas"]:
            cat = category_from_question(qa["question"])
            if cat in TARGET:
                gold[cat] = [a["text"] for a in qa.get("answers", []) if a.get("text")]
        contracts[title] = {"title": title, "context": context, "gold": gold}
    return contracts


def _from_hf() -> dict[str, dict]:
    """Load via the HuggingFace `datasets` library (cuad-qa)."""
    from datasets import load_dataset  # type: ignore

    ds = None
    for split in ("test", "train", "validation"):
        try:
            ds = load_dataset("theatticusproject/cuad-qa", split=split)
            break
        except Exception:
            continue
    if ds is None:
        raise RuntimeError("could not load theatticusproject/cuad-qa from HuggingFace")

    contracts: dict[str, dict] = {}
    for row in ds:
        title = row["title"]
        cat = category_from_question(row["question"])
        if cat not in TARGET:
            continue
        c = contracts.setdefault(
            title, {"title": title, "context": row["context"], "gold": {k: [] for k in TARGET}}
        )
        ans = row.get("answers") or {}
        texts = ans.get("text") or []
        if texts:
            c["gold"][cat] = list(dict.fromkeys(texts))  # dedupe, keep order
    return contracts


def main() -> None:
    local = Path(__file__).parent / "data" / "CUAD_v1.json"
    if local.exists():
        print(f"loading local {local}")
        contracts = _from_squad(local)
    else:
        print("loading theatticusproject/cuad-qa from HuggingFace")
        contracts = _from_hf()

    # Deterministic sample: prefer contracts that have a governing-law answer and
    # at least one dated answer (so both extractors have something to find),
    # then fall back to fill the quota; sort by title for reproducibility.
    def score(c: dict) -> tuple[int, int]:
        g = c["gold"]
        has_law = 1 if g.get("Governing Law") else 0
        has_date = 1 if (g.get("Effective Date") or g.get("Expiration Date")) else 0
        return (has_law + has_date, has_law)

    ordered = sorted(contracts.values(), key=lambda c: (-score(c)[0], -score(c)[1], c["title"]))
    sample = ordered[:N_CONTRACTS]

    OUT.write_text(
        json.dumps({"categories": CATEGORY_NAMES, "contracts": sample}, indent=2)
    )
    n_gold = sum(1 for c in sample for v in c["gold"].values() if v)
    print(f"wrote {OUT} — {len(sample)} contracts, {n_gold} non-empty gold cells")


if __name__ == "__main__":
    main()
