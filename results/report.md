# LexNLP vs LLM-native clause extraction on CUAD

A reproducible head-to-head of rule-based legal extraction (**LexNLP**) against **LLM-native** extraction (`Claude Haiku 4.5`) on a deterministic 20-contract sample of the public CUAD corpus, scored clause by clause against the Atticus gold annotations.

## Scoreboard

| Category | n | LexNLP recall | LexNLP precision | LexNLP avg candidates | LLM recall | LLM precision |
|---|--:|--:|--:|--:|--:|--:|
| Governing Law | 20 | — | — | — | 100% | 100% |
| Agreement Date | 19 | 89% | 22% | 6.4 | 79% | 94% |
| Effective Date | 19 | 89% | 22% | 6.5 | 84% | 100% |
| Expiration Date | 8 | 88% | 34% | 4.4 | 75% | 100% |

- **Recall** — did the extractor surface a value matching the gold clause.
- **LexNLP precision** — of every candidate LexNLP returned, the fraction that matched gold (date match is year **and** month). Low by construction: LexNLP returns *every* date in the document with no way to target the specific clause.
- **avg candidates** — the size of that bag.

### Reading the numbers honestly

LexNLP's high *recall* is a mirage. It returns the **identical date bag for Agreement, Effective and Expiration Date** (verified — same set of dates for all three), so the gold date being *somewhere in the bag* does not mean LexNLP can answer *which* date is which. The number that reflects a usable answer is **precision** — the chance a single pick from its bag is right — which is **22%–34%**. The LLM commits one targeted answer per clause at **94%+ precision**, so its *recall* is its usable accuracy. Read head-to-head, usable date-extraction accuracy is roughly **LexNLP 22%–34% vs LLM 75%–84%**, and on Governing Law it is **0% vs 100%** because LexNLP has no extractor for it at all.

## The rule-based blind spot: Governing Law

LexNLP ships no extractor that targets the governing-law clause — it can find geopolitical entities anywhere in a document, but not *the law that governs the contract*. On this sample its recall for Governing Law is **—** against the LLM's **100%**. This is the category a diligence engine most needs, and the one rule-based tooling cannot reach without bespoke clause logic — exactly the gap an LLM-native, jurisdiction-aware layer fills.

## Clause-by-clause: LexNLP miss, LLM hit

20 of 66 scored cells. Showing up to 25.

| Contract | Category | Gold (excerpt) | LLM answer | LexNLP bag size |
|---|---|---|---|--:|
| 2ThemartComInc_19990826_10 | Governing Law | This Agreement will be governed and construed in… | State of California | 0 |
| ABILITYINC_06_15_2020-EX-4 | Governing Law | This Agreement and any claim, controversy or dis… | State of Israel | 0 |
| ACCELERATEDTECHNOLOGIESHOL | Governing Law | The Joint Venturers declare that in entering int… | Commonwealth of Pennsylvania | 0 |
| ACCURAYINC_09_01_2010-EX-1 | Governing Law | This Agreement shall be governed by, and constru… | Federal Republic of Germany | 0 |
| ADAMSGOLFINC_03_21_2005-EX | Governing Law | This Agreement shall be governed and construed a… | State of Kansas | 0 |
| ADAPTIMMUNETHERAPEUTICSPLC | Governing Law | Any disputes or claims arising under this Agreem… | Texas | 0 |
| ADIANUTRITION,INC_04_01_20 | Governing Law | This Agreement shall be governed by and construe… | State of California | 0 |
| ADUROBIOTECH,INC_06_02_202 | Governing Law | This Agreement shall be construed and enforced i… | State of California | 0 |
| ADUROBIOTECH,INC_06_02_202 | Governing Law | This Agreement shall be construed and enforced i… | State of California | 0 |
| AIRSPANNETWORKSINC_04_11_2 | Governing Law | South Dakota | State of South Dakota | 0 |
| AIRTECHINTERNATIONALGROUPI | Governing Law | This Agreement takes effect upon its acceptance … | Texas | 0 |
| ALAMOGORDOFINANCIALCORP_12 | Governing Law | This  Agreement  shall  be  construed  in accord… | Kansas | 0 |
| ALLISONTRANSMISSIONHOLDING | Governing Law | THIS AGREEMENT SHALL BE GOVERNED IN ALL RESPECTS… | Delaware | 0 |
| AMBASSADOREYEWEARGROUPINC_ | Governing Law | This Agreement shall be governed by and       co… | State of California | 0 |
| AMERICANPHYSICIANSCAPITALI | Governing Law | This Agreement shall be interpreted under the   … | State of Nevada | 0 |
| AMERICASSHOPPINGMALLINC_12 | Governing Law | This Agreement shall be governed and construed a… | State of New York | 0 |
| ANIXABIOSCIENCESINC_06_09_ | Governing Law | This Agreement and the rights and obligations of… | State of Delaware | 0 |
| ARMSTRONGFLOORING,INC_01_0 | Governing Law | This Assignment shall be governed by the laws of… | Delaware | 0 |
| ASHWORTHINC_01_29_1999-EX- | Governing Law | This Agreement and its formation, operation and … | State of California | 0 |
| ASIANDRAGONGROUPINC_08_11_ | Governing Law | This Agreement shall be governed by and construe… | Province of British Columbia and the federal law… | 0 |

## Methodology & honest scope

- **Corpus**: CUAD v1 (Hendrycks et al., 2021; The Atticus Project; CC-BY-4.0). Deterministic 20-contract sample (`fetch_cuad.py`, sorted, fixed selection).
- **Categories**: four CUAD labels where the gold answer is a discrete *value* (so an LLM-vs-rule-based comparison is fair) — Governing Law plus the three date types (Agreement / Effective / Expiration). CUAD's Cap-On-Liability and Renewal-Term are deliberately excluded: their gold answers are clause *sentences*, not values, so scoring them as value extraction would be an apples-to-oranges artifact.
- **LexNLP**: the genuine `lexnlp.extract.en.dates` rule-based extractor; date extraction runs without the optional scikit-learn classifier so it is purely rule-based. The three date categories share that one extractor — LexNLP returns the same bag for all three. Governing Law has no LexNLP extractor.
- **LLM-native**: one structured API call per contract (`Claude Haiku 4.5`) extracting all four clauses at once, targeting the specific clause rather than returning a bag.
- **Matching**: identical for both sides — dates match on **year and month** (not year alone, which would inflate a tool that dumps many same-year dates); governing law matches on substring containment. Date cells whose gold has no explicit year are not scored. Rules: `benchmark/categories.py`.
- **Caveats**: a 20-contract sample is illustrative, not a leaderboard; LexNLP is an entity extractor measured on a clause task it was never built for — that asymmetry *is* the point, stated plainly rather than hidden. Everything is reproducible from the public corpus.
