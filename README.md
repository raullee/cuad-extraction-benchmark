# LexNLP vs LLM-native clause extraction on CUAD

A small, **fully reproducible** head-to-head benchmark of rule-based legal NLP
([LexNLP](https://github.com/LexPredict/lexpredict-lexnlp)) against **LLM-native**
extraction (Claude) on the public
[CUAD](https://github.com/TheAtticusProject/cuad) contract-understanding corpus,
scored clause by clause against the Atticus gold annotations.

> **Why this exists.** Off-the-shelf legal extraction tooling is rule-based: it
> finds *entities* (dates, amounts, parties) but has no notion of *clauses*
> (which date is the expiration date, what law governs the contract). This
> benchmark quantifies that gap on a public, reproducible corpus, from the
> lawyer's side rather than the pure-dev side — built by a practising Malaysian
> advocate who codes.

## The headline finding

LexNLP can surface every date, amount, and duration in a contract, but it returns
them as an undifferentiated **bag** — it cannot target *the expiration date* or
*the liability cap*. And for **Governing Law**, the category a diligence engine
most needs, LexNLP has no extractor that targets it at all. The LLM-native side
targets the specific clause. The scoreboard makes the gap numeric.

See [`results/report.md`](results/report.md) for the generated scoreboard, the
clause-by-clause miss table (where LexNLP misses but the LLM hits), and the full
methodology.

## Reproduce it

Requires [`uv`](https://docs.astral.sh/uv/) and an `ANTHROPIC_API_KEY`.

```bash
# put your key where it won't end up in shell history or a transcript:
echo 'ANTHROPIC_API_KEY=sk-ant-...' > .env

./run.sh            # builds envs, fetches CUAD, runs both extractors, scores
# or override the sample size / model:
CUAD_N=40 LLM_MODEL=claude-sonnet-4-6 ./run.sh
```

Outputs land in `results/`: `report.md` (human-readable) and `scores.json`
(full per-cell detail).

## How it works

| Stage | File | What it does |
| --- | --- | --- |
| Sample | `fetch_cuad.py` | Deterministically samples N contracts from CUAD v1 into `data/cuad_sample.json` (our own schema). |
| Rule-based | `benchmark/run_lexnlp.py` | Runs the genuine `lexnlp.extract.en.*` extractors (dates / durations / money) over each contract. Python 3.9 venv. |
| LLM-native | `benchmark/run_llm.py` | One structured Anthropic API call per contract extracting all five clauses at once (Claude Haiku 4.5 by default). Caches to avoid re-spend. |
| Score | `benchmark/score.py` | Scores both sides against gold with identical, lenient match rules; writes `results/`. |
| Mapping + matching | `benchmark/categories.py` | Category → extractor mapping and the gold-vs-prediction match logic. |

## Honest scope

- **20 contracts** is illustrative, not a leaderboard — scale with `CUAD_N`.
- LexNLP is an **entity** extractor measured on a **clause** task it was never
  built for. That asymmetry *is* the finding; it is stated plainly, not hidden.
  Date extraction runs **without** LexNLP's optional scikit-learn classifier, so
  it is purely rule-based.
- Match rules are deliberately lenient and **identical** for both sides (shared
  year/month for dates, shared numeric for money/durations, substring for
  governing law), so the gold sentence-fragments don't unfairly penalise either
  extractor.
- Everything derives from the public CUAD corpus; no private data.

## Credits & licence

- Corpus: **CUAD v1** — Hendrycks, Burns, Chen, Ball (2021), The Atticus Project,
  CC-BY-4.0.
- **LexNLP** — LexPredict, AGPL/commercial.
- Benchmark code: MIT © Raul Lee Bhaskaran. See [LICENSE](./LICENSE).
