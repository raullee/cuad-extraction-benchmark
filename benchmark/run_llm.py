"""
LLM-native side of the benchmark. Runs in the modern venv (anthropic SDK).

One structured call per contract extracts all five categories at once -- the
clause-targeting an LLM can do that a rule-based extractor cannot. Uses the
official Anthropic SDK with structured outputs so every response is valid JSON.

Model: claude-haiku-4-5 (the cheapest current Claude; the point is that even the
small model beats rule-based extraction on clause targeting -- Sonnet/Opus only
widen the gap). Override with LLM_MODEL.

Caching: results already in results/llm_pred.json are not re-requested, so reruns
cost nothing. Token usage is tallied and printed.

Requires ANTHROPIC_API_KEY in the environment.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from benchmark.categories import CATEGORIES  # noqa: E402

import anthropic  # noqa: E402

ROOT = Path(__file__).parent.parent
SAMPLE = ROOT / "data" / "cuad_sample.json"
OUT = ROOT / "results" / "llm_pred.json"

MODEL = os.environ.get("LLM_MODEL", "claude-haiku-4-5")
# Head + tail of the contract: governing law / signatures cluster at the end,
# term / effective dates near the front. Caps tokens without dropping the spans.
HEAD, TAIL = 70_000, 25_000

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {c.name: {"type": "string"} for c in CATEGORIES},
    "required": [c.name for c in CATEGORIES],
}

SYSTEM = (
    "You are a contract-analysis assistant. Extract the specific clause values "
    "requested, copying the exact text from the contract. If the contract does "
    "not state a value, return the single word NONE for that field. Do not "
    "explain or add commentary."
)


def clip(text: str) -> str:
    if len(text) <= HEAD + TAIL:
        return text
    return text[:HEAD] + "\n...[omitted]...\n" + text[-TAIL:]


def instruction() -> str:
    lines = ["Extract these clause values from the contract below:"]
    for c in CATEGORIES:
        lines.append(f'- "{c.name}": {c.prompt_hint}.')
    return "\n".join(lines)


def main() -> None:
    sample = json.loads(SAMPLE.read_text())
    preds: dict[str, dict[str, str]] = {}
    if OUT.exists():
        preds = json.loads(OUT.read_text())

    # Allow the key to come from a gitignored .env file so it never has to be
    # pasted into a shell command or a chat transcript.
    if not os.environ.get("ANTHROPIC_API_KEY"):
        envf = ROOT / ".env"
        if envf.exists():
            for line in envf.read_text().splitlines():
                if line.strip().startswith("ANTHROPIC_API_KEY") and "=" in line:
                    os.environ["ANTHROPIC_API_KEY"] = line.split("=", 1)[1].strip().strip("\"'")

    client = anthropic.Anthropic()
    instr = instruction()
    in_tok = out_tok = calls = 0

    for c in sample["contracts"]:
        title = c["title"]
        if title in preds:  # cached
            continue
        msg = client.messages.create(
            model=MODEL,
            max_tokens=600,
            system=SYSTEM,
            output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[
                {"role": "user", "content": f"{instr}\n\n=== CONTRACT ===\n{clip(c['context'])}"}
            ],
        )
        calls += 1
        in_tok += msg.usage.input_tokens
        out_tok += msg.usage.output_tokens
        text = "".join(b.text for b in msg.content if b.type == "text")
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            obj = {}
        preds[title] = {c2.name: str(obj.get(c2.name, "NONE")) for c2 in CATEGORIES}
        OUT.write_text(json.dumps(preds, indent=2))  # checkpoint every contract
        print(f"  llm: {title[:45]} done")

    print(
        f"\nmodel={MODEL}  new_calls={calls}  input_tokens={in_tok}  output_tokens={out_tok}"
    )
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
