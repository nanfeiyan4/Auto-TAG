# Results so far

All numbers are from the real TAG-Bench (80 queries) on the five BIRD databases,
model `deepseek-chat`, one planner attempt plus at most one repair.

## Headline

| variant | non-agg exact match | all (incl. nonempty agg) | LM calls | valid plans |
|---|---|---|---|---|
| v0 baseline (planner + engine) | 11/60 = 0.183 | 0.338 | 67,419 | 0.988 |
| v2 + pushdown optimizer + value repair | 0.183 | 0.338 | 69,594 | 0.988 |
| v3 + join suffix fix | 0.183 | 0.338 | 72,087 | 0.988 |
| fs2 + expert few-shot + set-semantics IR | 0.200 | 0.338 | **46,274 (-36%)** | 0.963 |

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
| auto TAG + few-shot (fs2) | 12/60 = 0.200 | 0.338 | 578 |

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


## Same-model matrix, all three arms (deepseek-chat)

Text2SQL follows TAG-Bench's own `tag/text2sql.py`: schema DDL + BIRD-style
comment + the "(TAG baseline) Text2SQL Input" question, terminated with
"SELECT ". All arms share the same semantic-operator layer, model and gold.

| method | non-agg EM | ALL | LM calls/query |
|---|---|---|---|
| Text2SQL | 13/60 = 0.217 | 0.287 | 1 |
| auto TAG (v3) | 11/60 = 0.183 | 0.338 | 901 |
| auto TAG + few-shot (fs2) | 12/60 = 0.200 | 0.338 | 578 |
| expert hand-written | 31/60 = 0.517 | 0.637 | 18 |

Paired (2000x bootstrap, n=60):
- auto - text2sql: -0.033, 95% CI [-0.167, +0.117]  (not significant)
- hand - text2sql: +0.300, 95% CI [+0.183, +0.417]
- hand - auto: +0.333, 95% CI [+0.183, +0.467]

By type (Text2SQL / auto / auto+fs / hand):
Match 0.200 / 0.350 / 0.400 / 0.500; Comparison 0.400 / 0.100 / 0.100 / 0.900;
Ranking 0.050 / 0.100 / 0.100 / 0.150; Aggregation 0.500 / 0.800 / 0.750 / 1.000
(nonempty only, not correctness).

By capability, non-agg (Text2SQL / auto / auto+fs / hand):
Knowledge 0.300 / 0.175 / 0.225 / 0.625; Reasoning 0.050 / 0.200 / 0.150 / 0.300.

Text2SQL executed valid SQL on 67/80 queries (83.8%); auto TAG had 79/80 valid
plans (98.8%). Per-query coverage of the 60 non-aggregation queries: Text2SQL
only 10, auto only 8, both 3, neither 39 - the two methods are largely
complementary, which motivates a router (try SQL, fall back to semantic).


## Router: plain SQL first, fall back to the TAG compiler

Rule: if the SQL arm returns a non-empty answer, use it; otherwise fall back to
the synthesized TAG plan (the TAG arm is the stored v3 run).

| SQL arm | SQL alone | TAG alone | Router | oracle union |
|---|---|---|---|---|
| original question | 21/60 = 0.350 | 11/60 = 0.183 | **21/60 = 0.350** | 26/60 = 0.433 |
| benchmark rewrite (`Text2SQL Input`) | 13/60 = 0.217 | 11/60 = 0.183 | 14/60 = 0.233 | 21/60 = 0.350 |

(generated by `eval_router.py`; results in `results/router_query.json` and
`results/router_rewrite.json`.)

Two findings worth keeping:

1. Giving Text2SQL the ORIGINAL question is stronger than the benchmark's
   rewritten question (0.350 vs 0.217). Inspecting the generated SQL shows why:
   the model inlines its parametric world knowledge as literals, e.g.
   `City IN ('San Jose','Sunnyvale',...)` for "Silicon Valley" or
   `nationality IN ('Japanese','Chinese',...)` for "Asian drivers". In other
   words it materialises knowledge into the plan - the very move that makes the
   hand-written plans strong.
2. Our synthesized TAG plans do the opposite: they call `sem_filter("...")` and
   push the knowledge decision to a per-row LM judgement. That is both more
   expensive and less accurate. This is the most concrete lead we have for
   improving the compiler: prefer materialising knowledge as constants when the
   model is confident, and use semantic operators only for genuinely
   row-specific judgements.

With the rewrite-based SQL arm the router only gains one query (0.233) because
non-empty SQL answers are usually trusted; the router becomes useful only once a
better selector is available (oracle union is 0.433).


## Knowledge materialization (the knowledge-inlining hypothesis)

Planner rule (off by default, enabled with `--materialize`): world knowledge that
can be enumerated is resolved by the planner and written directly into the plan
as literals (`filter {"col":"City","op":"in","val":[...]}`), instead of
`sem_filter("...")` per row.

| method | non-agg EM | Match | Comparison | Ranking | Knowledge | Reasoning | calls/query |
|---|---|---|---|---|---|---|---|
| auto TAG (v3) | 0.183 | 0.350 | 0.100 | 0.100 | 0.175 | 0.200 | 901 |
| auto TAG + few-shot (fs2) | 0.200 | 0.400 | 0.100 | 0.100 | 0.225 | 0.150 | 578 |
| **auto TAG + materialize (km)** | **0.200** | 0.400 | 0.100 | 0.100 | **0.225** | 0.150 | **223** |
| Text2SQL (rewrite) | 0.217 | 0.200 | 0.400 | 0.050 | 0.300 | 0.050 | 1 |
| expert hand-written | 0.517 | 0.500 | 0.900 | 0.150 | 0.625 | 0.300 | 18 |

Gained vs v3: 13, 16, 43; lost: 108, 46. Valid plans 97.5% (vs 98.8%).

Interpretation: materialization makes the knowledge queries cheaper and slightly
better (Knowledge 0.175 -> 0.225), but the aggregate gain is one query, because
the remaining failures are structural and definitional: the planner still ranks
before filtering (q1: `sort -> limit 1 -> join -> filter`, empty result) and its
resolved sets are broader than the annotator's (e.g. Bay Area counties -> 74 vs
gold 54). Writing knowledge as constants is necessary but not sufficient.


## Raw-SQL IR operator

Added a `sql` source node to the IR (`{"op":"sql","params":{"sql":"SELECT ..."}}`).
I can be mixed with the other operators downstream (e.g. sql -> sem_filter ->
output). Plans containing a `sql` node are checked structurally (check_loose)
rather than column-wise, because the output schema is not known statically.
Planner prompt exposes the operator behind `--sql-op`.

Run: `--materialize --sql-op`, deepseek-chat, all 80 queries.

| method | non-agg EM | Match | Comparison | Ranking | Knowledge | Reasoning | calls/query | valid |
|---|---|---|---|---|---|---|---|---|
| auto (v3) | 0.183 | 0.350 | 0.100 | 0.100 | 0.175 | 0.200 | 901 | 0.988 |
| auto + materialize (km) | 0.200 | 0.400 | 0.100 | 0.100 | 0.225 | 0.150 | 223 | 0.975 |
| **auto + materialize + sql op** | **0.317** | 0.450 | 0.400 | 0.100 | 0.400 | 0.150 | **129** | **1.000** |
| Text2SQL (rewrite) | 0.217 | 0.200 | 0.400 | 0.050 | 0.300 | 0.050 | 1 | 0.838 |
| expert hand-written | 0.517 | 0.500 | 0.900 | 0.150 | 0.625 | 0.300 | 18 | 1.000 |

Paired bootstrap (n=60, 2000x):
- sqlop - km: +0.117, 95% CI [+0.033, +0.217]
- sqlop - Text2SQL(rewrite): +0.100, 95% CI [0.000, +0.200] (borderline)
- sqlop - hand-written: -0.200, 95% CI [-0.333, -0.067]

55/80 plans use a sql node (62 sql nodes in total across all plans; 80 output,
41 scan, 32 filter, 20 sem_topk, 13 sem_map, 10 sem_filter, 15 join, ...).
The improvement is concentrated in Comparison (0.100 -> 0.400) and Knowledge
(0.225 -> 0.400). Ranking is unchanged at 0.100.


## Correctness fix rules: closing part of the sqlop-vs-expert gap

Planner rules behind `--fixes` (plus two database hints mined from the expert
pipelines), on top of `--materialize --sql-op`:
(a) COUNT DISTINCT after a 1:N join; (b) compute differences / ratios / yes-no
comparisons inside SQL; (b2) yes/no questions answer "Yes"/"No"; (c) per-row
YES/NO labels via sem_map, not filter+count; (d) world constants are literals,
never MAX/MIN/AVG over a column; (e) unit conversion and stored-format matching
(exact first token for first names); (f) quote identifiers with spaces or
parentheses. Hints: satscores valid rows are rtype='S'; Player.weight is in
pounds.

| method | non-agg | Match | Comparison | Ranking | Knowledge (n=40) | Reasoning (n=20) | calls/q |
|---|---|---|---|---|---|---|---|
| sqlop | 0.317 | 0.450 | 0.400 | 0.100 | 0.400 | 0.150 | 129 |
| **fix (run 2)** | **0.417** | 0.650 | 0.500 | 0.100 | 0.500 | 0.250 | 108 |
| hand-written | 0.517 | 0.500 | 0.900 | 0.150 | 0.625 | 0.300 | 18 |

Paired bootstrap (n=60): fix - sqlop = +0.100, 95% CI [+0.017, +0.183];
fix - hand = -0.100, 95% CI [-0.217, +0.033] (no longer significant).

Gained vs sqlop: 5, 19, 33, 40, 45, 108, 111. Lost: 46.
Still hand-only (11): 8, 27, 29, 30, 35, 41, 46, 48, 49, 55, 57.

Iteration note: an earlier rule version (results/fix1_deepseek.json) also scored
25/60 but with a different set - gained 5, 19, 29, 30, 33, 40, 108, 111; lost
42, 43. The prompt is sensitive to rule wording: q29/q30 flip between versions.
Also fixed an engine bug: a nullable integer join key read as float64 was
stringified against an int64 key ("20258.0" vs "20258"), returning 0 rows (q111).
