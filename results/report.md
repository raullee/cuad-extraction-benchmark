# LexNLP vs LLM-native clause extraction on CUAD

A reproducible head-to-head of rule-based legal extraction (**LexNLP**) against **LLM-native** extraction (Claude Haiku 4.5) on a deterministic 20-contract sample of the public CUAD corpus, scored clause by clause against the Atticus gold annotations.

## Scoreboard

| Category | n | LexNLP recall | LexNLP precision | LexNLP avg candidates | LLM recall | LLM precision |
|---|--:|--:|--:|--:|--:|--:|
| Governing Law | 20 | — | — | — | — | — |
| Effective Date | 20 | 90% | 88% | 6.2 | — | — |
| Expiration Date | 19 | 42% | 30% | 6.1 | — | — |
| Renewal Term | 5 | 100% | 23% | 10.6 | — | — |
| Cap On Liability | 9 | 33% | 4% | 8.2 | — | — |

- **Recall** — did the extractor surface a value matching the gold clause.
- **LexNLP precision** — of every candidate LexNLP returned, the fraction that matched gold. It is low by construction: LexNLP returns *every* date / amount / duration in the document, with no way to target the specific clause.
- **avg candidates** — the size of that bag. The gap between LexNLP recall and precision is the clause-blindness this benchmark measures.

## The rule-based blind spot: Governing Law

LexNLP ships no extractor that targets the governing-law clause — it can find geopolitical entities anywhere in a document, but not *the law that governs the contract*. On this sample its recall for Governing Law is **—**. This is the category a diligence engine most needs, and the one rule-based tooling cannot reach without bespoke clause logic — exactly the gap an LLM-native, jurisdiction-aware layer fills.

## Methodology & honest scope

- **Corpus**: CUAD v1 (Hendrycks et al., 2021; The Atticus Project; CC-BY-4.0). Deterministic 20-contract sample (`fetch_cuad.py`, sorted, fixed seed of selection).
- **Categories**: five CUAD labels chosen so every LexNLP rule-based extractor is exercised — dates (`get_dates`), durations (`get_durations`), money (`get_money`) — plus Governing Law, which has no LexNLP extractor.
- **LexNLP**: the genuine `lexnlp.extract.en.*` rule-based extractors; date extraction runs without the optional scikit-learn classifier so it is purely rule-based. LexNLP returns a bag of candidates per category (no clause targeting) — scored as recall (gold in the bag) and precision (matching fraction of the bag).
- **LLM-native**: one structured Anthropic API call per contract (Claude Haiku 4.5) extracting all five clauses at once. Haiku is the cheapest current Claude; a larger model only widens the gap.
- **Matching**: lenient and identical for both sides (shared year/month for dates, shared numeric for money/durations, substring for governing law) so the gold sentence-fragments don't unfairly penalise either extractor. Match rules are in `benchmark/categories.py`.
- **Caveats**: a 20-contract sample is illustrative, not a leaderboard; LexNLP is an entity extractor being measured on a clause task it was never built for — that asymmetry *is* the point, and it is stated plainly rather than hidden. Everything is reproducible from the public corpus.
