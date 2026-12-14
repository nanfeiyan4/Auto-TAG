# Results so far

All numbers are from the real TAG-Bench (80 queries) on the five BIRD databases,
model `deepseek-chat`, one planner attempt plus at most one repair.

## Headline

| variant | non-agg exact match | all (incl. nonempty agg) | LM calls | valid plans |
|---|---|---|---|---|
| v0 baseline (planner + engine) | 11/60 = 0.183 | 0.338 | 67,419 | 0.988 |
| v2 + pushdown optimizer + value repair | 0.183 | 0.338 | 69,594 | 0.988 |
| v3 + join suffix fix | 0.183 | 0.338 | 72,087 | 0.988 |
| fs2 + expert few-shot + set-semantics IR | 0.183 | 0.338 | **46,274 (-36%)** | 0.963 |

The paper's hand-written TAG reports 0.55 on the same 60 non-aggregation
queries with Llama-3.1-70B, so this is not a like-for-like comparison
(different model, different budget), but the gap is large and stable.

## What actually fails

Error attribution on the 80 queries: answer_mismatch 32%, empty_result 14%,
ranking_wrong_set 14%, exec_error 4%, plan_invalid 1%, ok 34%.

Decomposition of the 60 non-aggregation queries: 13 produce nothing, 47 produce
an answer, of which 11 are correct (23.4% conditional accuracy). Once the plan
compiles and executes, most errors are judgement errors.

## Operator-level reliability (synthetic corpus, construction-time labels)

| predicate | precision | recall | notes |
|---|---|---|---|
| `is positive` | 1.000 | 1.000 | objective predicate |
| `is sarcastic` | 0.286 -> 0.458 | 1.000 | a definition slot in the prompt lifts precision 1.6x |
| `is a classic` | 0.000 | 0.000 | needs world knowledge; synthetic titles carry none |

## By capability on TAG-Bench

Knowledge 0.175 (n=40) vs Reasoning 0.500 (n=40). The paper's hand-written
pipelines are balanced (0.53 / 0.60). The asymmetry suggests the expert's
advantage on knowledge queries comes from knowledge encoded in the plan
(domain constants such as `rtype = 'S'`, membership lists such as Bay Area
counties), not from the TAG paradigm itself.

## Infrastructure findings worth keeping

1. 98.8% of synthesized plans pass static validation on real BIRD schemas:
   query synthesis is no longer the bottleneck.
2. Cost is heavy-tailed: median 4 LM calls per query, mean 861, max 15,840.
   Three queries consume more than half of the budget.
3. Value grounding (guessing a literal that is 0/1 in the data but "Y" in the
   prompt) and join-key handling (TEXT with leading zeros) are the two most
   common silent killers.
4. Expert idiom `project -> distinct -> sem_filter -> filter(ref)` is 36%
   cheaper than row-wise semantic filtering but did not change accuracy.

## Same-model comparison (deepseek-chat, both arms)

The hand-written pipelines from TAG-Bench's `hand_written.py` were re-run on
deepseek-chat. LOTUS was replaced by an equivalent operator shim
(`run_handwritten.py`) so both arms share the same semantic-operator layer; the
hardcoded gpt-4o knowledge lookups inside `hand_written.py` were also routed to
deepseek-chat, otherwise the baseline would silently use a different model for
the world-knowledge queries.

| method | non-agg EM | ALL | LM calls/query |
|---|---|---|---|
| expert hand-written | 31/60 = 0.517 | 0.637 | 18 |
| auto TAG (v3) | 11/60 = 0.183 | 0.338 | 901 |
| auto TAG + few-shot (fs2) | 11/60 = 0.183 | 0.338 | 578 |

Paired difference (hand - auto) = +0.333, 95% CI [0.183, 0.467]
(2000x bootstrap, n=60). Hand-only correct: 24, auto-only correct: 4, both
wrong: 25.

By type (hand / auto): Match 0.500 / 0.350, Comparison 0.900 / 0.100,
Ranking 0.150 / 0.100, Aggregation 1.0 / 0.8 (nonempty only, not correctness).

By capability (non-agg): Knowledge 0.625 / 0.175, Reasoning 0.300 / 0.200.

The paper reports 0.55 for the hand-written baseline; the same-model
replication lands at 0.517, so the reference point reproduces. The gap
therefore cannot be explained by the model swap: with the same model, the gap
is 33 points and statistically clear.
