"""
LLM-native side via Google Gemini (gemini-2.5-flash by default).

Same design as run_llm.py: one structured call per contract extracting all five
categories at once. Writes results/llm_pred.json (+ results/llm_meta.json so the
report names the model that actually ran). Caches to avoid re-spend.

Requires GEMINI_API_KEY (env or a gitignored .env in the project root).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from benchmark.categories import CATEGORIES  # noqa: E402
from benchmark.run_llm import HEAD, TAIL, SYSTEM, clip, instruction  # reuse shared bits

from google import genai  # noqa: E402
from google.genai import types  # noqa: E402

ROOT = Path(__file__).parent.parent
SAMPLE = ROOT / "data" / "cuad_sample.json"
OUT = ROOT / "results" / "llm_pred.json"
META = ROOT / "results" / "llm_meta.json"
MODEL = os.environ.get("LLM_MODEL", "gemini-2.5-flash")


def _load_key() -> str | None:
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if key:
        return key
    envf = ROOT / ".env"
    if envf.exists():
        for line in envf.read_text().splitlines():
            s = line.strip()
            if s.startswith(("GEMINI_API_KEY", "GOOGLE_API_KEY")) and "=" in s:
                return s.split("=", 1)[1].strip().strip("\"'")
    return None


def main() -> None:
    key = _load_key()
    if not key:
        sys.exit("GEMINI_API_KEY not set (export it, or add it to .env).")

    sample = json.loads(SAMPLE.read_text())
    preds: dict[str, dict[str, str]] = json.loads(OUT.read_text()) if OUT.exists() else {}

    client = genai.Client(api_key=key)
    instr = instruction() + '\n\nReturn a JSON object whose keys are exactly the five quoted category names above and whose values are the extracted text or "NONE".'
    in_tok = out_tok = calls = 0

    for c in sample["contracts"]:
        title = c["title"]
        if title in preds:
            continue
        resp = client.models.generate_content(
            model=MODEL,
            contents=f"{instr}\n\n=== CONTRACT ===\n{clip(c['context'])}",
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM,
                response_mime_type="application/json",
                max_output_tokens=800,
                temperature=0,
            ),
        )
        calls += 1
        um = resp.usage_metadata
        in_tok += getattr(um, "prompt_token_count", 0) or 0
        out_tok += getattr(um, "candidates_token_count", 0) or 0
        try:
            obj = json.loads(resp.text)
        except (json.JSONDecodeError, TypeError):
            obj = {}
        preds[title] = {c2.name: str(obj.get(c2.name, "NONE")) for c2 in CATEGORIES}
        OUT.write_text(json.dumps(preds, indent=2))
        print(f"  gemini: {title[:45]} done")

    META.write_text(json.dumps({"model": MODEL, "provider": "Google Gemini"}, indent=2))
    print(f"\nmodel={MODEL}  new_calls={calls}  input_tokens={in_tok}  output_tokens={out_tok}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
