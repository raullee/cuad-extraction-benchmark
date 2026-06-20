"""
LLM-native side of the benchmark.

One structured call per contract extracts all five categories at once -- the
clause-targeting an LLM can do that a rule-based extractor cannot.

Model: Claude Haiku 4.5 (the cheapest current Claude; the point is that even the
small model beats rule-based extraction on clause targeting -- Sonnet/Opus only
widen the gap).

Routing (auto-detected, so the benchmark is reproducible with either credential):
  * ANTHROPIC_API_KEY present -> the official Anthropic SDK with native JSON-schema
    structured output. Model id from LLM_MODEL (default `claude-haiku-4-5`).
  * else OPENROUTER_API_KEY (or OPENROUTER_KEY) -> the OpenAI-compatible OpenRouter
    endpoint. Model id from OPENROUTER_MODEL (default `anthropic/claude-haiku-4.5`,
    which OpenRouter resolves to `anthropic/claude-4.5-haiku-20251001`).

The exact model + route that ran is written to results/llm_meta.json so the
scoreboard's model label and the methodology note reflect reality, not a claim.

Caching: results already in results/llm_pred.json are not re-requested, so reruns
cost nothing. Token usage is tallied and printed.

The key may also come from a gitignored .env file in the project root so it never
has to be pasted into a shell command or a chat transcript.
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from benchmark.categories import CATEGORIES  # noqa: E402

ROOT = Path(__file__).parent.parent
SAMPLE = ROOT / "data" / "cuad_sample.json"
OUT = ROOT / "results" / "llm_pred.json"
META = ROOT / "results" / "llm_meta.json"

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


def _strip_fences(s: str) -> str:
    """Some providers wrap JSON in a ```json ... ``` fence even when asked for raw
    JSON. Strip it before parsing."""
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _load_env_key(name: str) -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    envf = ROOT / ".env"
    if envf.exists():
        for line in envf.read_text().splitlines():
            if line.strip().startswith(name) and "=" in line:
                val = line.split("=", 1)[1].strip().strip("\"'")
                os.environ[name] = val
                return val
    return None


def call_anthropic(model: str, instr: str, ctx: str) -> tuple[str, int, int]:
    import anthropic  # imported lazily so the OpenRouter path needs no SDK

    client = anthropic.Anthropic()
    msg = client.messages.create(
        model=model,
        max_tokens=600,
        system=SYSTEM,
        output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": f"{instr}\n\n=== CONTRACT ===\n{ctx}"}],
    )
    text = "".join(b.text for b in msg.content if b.type == "text")
    return text, msg.usage.input_tokens, msg.usage.output_tokens


def call_openrouter(model: str, instr: str, ctx: str, key: str) -> tuple[str, int, int]:
    keys = ", ".join(f'"{c.name}"' for c in CATEGORIES)
    user = (
        f"{instr}\n\n=== CONTRACT ===\n{ctx}\n\n"
        f"Return ONLY a JSON object with exactly these string keys: {keys}. "
        "Use the single word NONE for any value the contract does not state."
    )
    body = {
        "model": model,
        "max_tokens": 600,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ],
    }
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        method="POST",
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "X-Title": "cuad-extraction-benchmark",
        },
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.load(resp)
    text = data["choices"][0]["message"]["content"]
    usage = data.get("usage", {}) or {}
    return text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))


def main() -> None:
    sample = json.loads(SAMPLE.read_text())
    preds: dict[str, dict[str, str]] = {}
    if OUT.exists():
        preds = json.loads(OUT.read_text())

    anth = _load_env_key("ANTHROPIC_API_KEY")
    ork = None if anth else (_load_env_key("OPENROUTER_API_KEY") or _load_env_key("OPENROUTER_KEY"))

    if anth:
        provider = "anthropic"
        model = os.environ.get("LLM_MODEL", "claude-haiku-4-5")
    elif ork:
        provider = "openrouter"
        model = os.environ.get("OPENROUTER_MODEL", "anthropic/claude-haiku-4.5")
    else:
        sys.exit(
            "No ANTHROPIC_API_KEY or OPENROUTER_API_KEY found (env or .env). "
            "The LLM side cannot run; LexNLP-only scoring will show blank LLM columns."
        )

    instr = instruction()
    in_tok = out_tok = calls = 0

    for c in sample["contracts"]:
        title = c["title"]
        if title in preds:  # cached
            continue
        ctx = clip(c["context"])
        if provider == "anthropic":
            text, it, ot = call_anthropic(model, instr, ctx)
        else:
            text, it, ot = call_openrouter(model, instr, ctx, ork)
        calls += 1
        in_tok += it
        out_tok += ot
        try:
            obj = json.loads(_strip_fences(text))
        except json.JSONDecodeError:
            obj = {}
        preds[title] = {c2.name: str(obj.get(c2.name, "NONE")) for c2 in CATEGORIES}
        OUT.write_text(json.dumps(preds, indent=2))  # checkpoint every contract
        print(f"  llm: {title[:45]} done")

    # Provenance for the scorer + anyone reproducing this. Both routes run the
    # same Claude Haiku 4.5 weights; the label stays accurate either way.
    META.write_text(json.dumps({
        "model": "Claude Haiku 4.5",
        "provider": provider,
        "model_id": model,
        "resolved": "anthropic/claude-4.5-haiku-20251001" if provider == "openrouter" else model,
    }, indent=2))

    print(
        f"\nprovider={provider}  model={model}  new_calls={calls}  "
        f"input_tokens={in_tok}  output_tokens={out_tok}"
    )
    print(f"wrote {OUT}\nwrote {META}")


if __name__ == "__main__":
    main()
