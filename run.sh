#!/usr/bin/env bash
# Reproduce the benchmark end to end. Requires `uv` and an ANTHROPIC_API_KEY
# (export it, or drop ANTHROPIC_API_KEY=... into a .env file in this directory).
set -euo pipefail
cd "$(dirname "$0")"

echo "==> environments"
uv venv --python 3.12 .venv >/dev/null 2>&1 || true
uv pip install --python .venv datasets anthropic >/dev/null

uv venv --python 3.9 .venv-lexnlp >/dev/null 2>&1 || true
uv pip install --python .venv-lexnlp --no-deps lexnlp >/dev/null
uv pip install --python .venv-lexnlp regex python-dateutil num2words pandas nltk dateparser scikit-learn >/dev/null
.venv-lexnlp/bin/python -c "import nltk; [nltk.download(p, quiet=True) for p in ('punkt','punkt_tab','averaged_perceptron_tagger','averaged_perceptron_tagger_eng','maxent_ne_chunker','words','stopwords')]"

echo "==> data"
[ -f data/CUAD_v1.json ] || { curl -sL -o data/data.zip https://github.com/TheAtticusProject/cuad/raw/main/data.zip; unzip -o -q data/data.zip CUADv1.json -d data && mv -f data/CUADv1.json data/CUAD_v1.json; rm -f data/data.zip; }
CUAD_N="${CUAD_N:-20}" .venv/bin/python fetch_cuad.py

echo "==> lexnlp (rule-based)"
PYTHONWARNINGS=ignore .venv-lexnlp/bin/python benchmark/run_lexnlp.py

echo "==> llm-native"
# Pick the runner by the key available: Claude (run_llm.py, Anthropic or OpenRouter)
# or Gemini (run_gemini.py). The committed results/ used gemini-2.5-flash.
if [ -n "${ANTHROPIC_API_KEY:-}${OPENROUTER_API_KEY:-}" ] || grep -qE '^(ANTHROPIC|OPENROUTER)_API_KEY' .env 2>/dev/null; then
  .venv/bin/python benchmark/run_llm.py
else
  uv pip install --python .venv google-genai >/dev/null
  .venv/bin/python benchmark/run_gemini.py
fi

echo "==> score"
.venv/bin/python benchmark/score.py
echo "==> done. see results/report.md"
