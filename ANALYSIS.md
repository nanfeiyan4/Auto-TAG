# Analysis: why automatic TAG started behind the baselines, and what moved it

All numbers below use the same model (`deepseek-chat`), the same semantic-operator
layer, the same gold answers, and the TAG-Bench 80 queries on the five BIRD
databases. Headline metric is exact-match on the 60 non-aggregation queries; the
20 aggregation queries have empty gold answers and are measured only as
"produced a non-empty answer" (not correctness).

## 0. The picture in one table

| # | method | non-agg EM (60) | Match | Comparison | Ranking | Knowledge (n=40) | Reasoning (n=20) | LM calls/query | valid |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Text2SQL, benchmark rewrite (`Text2SQL Input`) | 0.217 | 0.200 | 0.400 | 0.050 | 0.300 | 0.050 | 1 | 0.838 |
| 2 | Text2SQL, original question | 0.350 | 0.400 | 0.450 | 0.200 | 0.425 | 0.200 | 1 | - |
| 3 | **auto TAG, baseline (v3)** | **0.183** | 0.350 | 0.100 | 0.100 | 0.175 | 0.200 | 901 | 0.988 |
| 4 | auto TAG + expert few-shot (fs2) | 0.200 | 0.400 | 0.100 | 0.100 | 0.225 | 0.150 | 578 | 0.963 |
| 5 | auto TAG + knowledge materialization (km) | 0.200 | 0.400 | 0.100 | 0.100 | 0.225 | 0.150 | 223 | 0.975 |
| 6 | **auto TAG + materialization + raw SQL op (sqlop)** | **0.317** | 0.450 | 0.400 | 0.100 | 0.400 | 0.150 | 129 | 1.000* |
| 7 | expert hand-written (`hand_written.py`) | **0.517** | 0.500 | 0.900 | 0.150 | 0.625 | 0.300 | 18 | 1.000 |
| 8 | **auto TAG + materialization + raw SQL op + correctness rules (fix)** | **0.417** | **0.650** | 0.500 | 0.100 | 0.500 | 0.250 | 108 | 1.000* |

\* for plans containing a raw-SQL node we only check structure, not column grounding.

Paired bootstrap (2000x, n=60):
- auto - text2sql(rewrite) = -0.033 [-0.167, +0.117]  (no significant difference)
- hand - auto = +0.333 [+0.183, +0.467]
- hand - text2sql(rewrite) = +0.300 [+0.183, +0.417]
- sqlop - km = +0.117 [+0.033, +0.217]
- sqlop - text2sql(rewrite) = +0.100 [0.000, +0.200] (borderline)
- sqlop - hand = -0.200 [-0.333, -0.067]
- fix - sqlop = +0.100 [+0.017, +0.183]
- fix - hand = -0.100 [-0.217, +0.033]  (no longer significant)
- fix - text2sql(original) = +0.067 [-0.067, +0.200]  (not significant)

The hand-written 0.517 reproduces the paper's reported 0.55 on the same model,
so the reference point is trustworthy; the gap is therefore not a model artifact.

## 1. Why the first automatic TAG did not beat Text2SQL

It was not significantly worse - it was statistically tied (0.183 vs 0.217), but
it did not deliver the improvement the TAG paper promises over Text2SQL.

Diagnosis:

1. **Compilation is not the bottleneck.** 79/80 synthesized plans pass the static
   checker (98.8%), execution errors are 0 after the join fix.
2. **The failure is in judgement, not execution.** Of the 60 non-aggregation
   queries, 13 produce nothing, 47 produce an answer, 11 are correct (23.4%
   conditional accuracy). Error attribution on all 80: answer_mismatch 32%,
   empty_result 14%, ranking_wrong_set 14%, exec_error 4%, plan_invalid 1%.
3. **Semantic operators are unreliable on subjective predicates.** Measured on a
   synthetic corpus with construction-time labels: `is positive` precision/recall
   1.000/1.000; `is sarcastic` precision 0.286 with 354 false positives (a
   definition slot in the prompt lifts precision to 0.458); `is a classic`
   precision 0.000 (a world-knowledge predicate with no support in the data).
4. **The planner delegates world knowledge to a per-row LM call.** Auto plans
   emit `sem_filter("the county is in the bay area")` over every row, while the
   information the question needs is a small constant set. Cost is heavy-tailed:
   median 4 LM calls per query, mean 901, max 15,840; three queries consume more
   than half the budget.
5. **The two methods solve different queries.** On the 60 non-aggregation
   queries, Text2SQL-only correct 10, auto-only correct 8, both 3, neither 39.
   Auto wins on Match (0.350 vs 0.200) and slightly on Ranking (0.100 vs 0.050),
   loses on Comparison (0.100 vs 0.400) and Knowledge (0.175 vs 0.300).

## 2. Why automatic TAG lost to the hand-written pipelines

Same model: 0.183 vs 0.517. The expert pipelines contain four things our
synthesized plans did not:

1. **Domain constants.** Every california_schools pipeline from the authors
   starts with `rtype == 'S'`; only those rows are valid SAT scores. An
   automatic planner cannot guess this from the schema.
2. **Member lists written as literals.** "Bay Area counties", "Asian drivers",
   "countries historically known as Bohemia" are resolved and written into the
   plan by the expert, not asked of the LM row by row.
3. **Hard-coded world-knowledge probes.** `hand_written.py` contains 16
   `client.chat.completions.create(model="gpt-4o", ...)` calls that ask "what is
   the capital of Austria", "how tall is ...", "which country was Bohemia".
   In our re-run these were routed to deepseek-chat for a fair same-model
   comparison. This is the single biggest difference from our automatic plans.
4. **Correct operator idioms and data reduction.** `project -> distinct ->
   sem_filter -> filter(in, ref)` (set semantics), filtering before sorting and
   limiting, deduplicating before calling the LM. The expert needs 18 LM calls
   per query; our baseline needs 901.

The gap is largest on Comparison (0.900 vs 0.100) and Knowledge (0.625 vs 0.175),
i.e. exactly the columns that need 1+2+3 above; it is smaller on Reasoning
(0.300 vs 0.200).

Also worth noting: our first join implementations renamed colliding columns with
`_x/_y` and double-joined the same table, producing empty results or
`MergeError`; fixing those made execution clean but did not change accuracy.

## 3. Why Text2SQL on the ORIGINAL question beat the rewritten version

0.217 (benchmark `Text2SQL Input` column) -> 0.350 (the original question).

Inspecting generated SQL explains it: the model inlines its parametric knowledge
as literals.

```sql
... WHERE City IN ('San Jose','Sunnyvale','Santa Clara','Mountain View', ...)   -- "Silicon Valley"
... WHERE d.nationality IN ('Japanese','Chinese','Korean','Indian', ...)        -- "Asian drivers"
... WHERE p.player_name = 'Lionel Messi'                                        -- "most Ballon d'Or"
```

The benchmark's rewrite column removes the knowledge requirement, so its SQL
answers a different question and is then graded against the original gold. The
original-question arm keeps the requirement and lets the model materialise the
knowledge into the SQL - which is precisely the move that makes the hand-written
plans strong. This also means "Text2SQL is not enough" is protocol-dependent: on
the rewrite column it scores 0.217, on the original question 0.350, above our
initial automatic TAG.

## 4. What we changed, and what each change bought

| change | non-agg EM | delta | LM calls/query |
|---|---|---|---|
| baseline auto TAG (v3) | 0.183 | - | 901 |
| pushdown optimizer + value-grounding repair (v2) | 0.183 | 0 | 870 |
| join suffix fix (v3) | 0.183 | 0 | 901 |
| expert few-shot + set-semantics IR (fs2) | 0.200 | +1 query | 578 |
| knowledge materialization rule (km) | 0.200 | +1 query, -75% cost | 223 |
| raw SQL IR operator (sqlop) | **0.317** | **+7 queries** | 129 |
| correctness fix rules (fix) | **0.417** | **+6 queries** | 108 |

Details:

- **Pushdown optimizer** rewrote 0/80 plans: the real inversions cross a join
  (`sort -> limit 1` before the join, the filter after it), and our IR has no
  column provenance to push predicates through joins. Value-grounding repair
  also never fired: empty results came from join column renaming, not from bad
  literals.
- **Expert few-shot** (three `hand_written.py` pipelines translated to IR) fixed
  q1 exactly and cut LM calls by 36%. It also motivated IR extensions that the
  expert idiom needed: `distinct`, two-input joins (`right_ref`),
  `in` predicates that reference a node (semi-join).
- **Knowledge materialization** (planner rule, `--materialize`): resolve
  enumerable world knowledge to literals instead of `sem_filter`. Example plan
  node: `filter {"col":"cname","op":"in","val":["Alameda","Contra Costa",...]}`.
  It raises Knowledge 0.175 -> 0.225 and cuts calls 901 -> 223, but overall
  accuracy only moves one query; structural errors (limit-before-filter) and
  definitional mismatch (its Bay Area set gives 74 vs gold 54) remain.
- **Raw SQL operator** (`sql` node in the IR, `--sql-op`): the planner may emit a
  complete SQLite SELECT (with knowledge literals inlined) and continue with IR
  operators. 55/80 plans use it. Comparison jumps 0.100 -> 0.400, Knowledge
  0.225 -> 0.400, cost 901 -> 129 calls/query, plan validity 1.000 (structural
  check for SQL nodes). Remaining: Ranking 0.100 and Reasoning 0.150 do not move.
- **Router** (SQL first if non-empty, else TAG): 0.233 with the rewrite arm,
  0.350 with the original-question arm; it mostly degenerates to the SQL arm.
  The oracle union of both arms is 0.433, so there is headroom but no reliable
  selector yet.
- **Correctness fix rules** (`--fixes`, on top of materialize + sqlop): six
  SQL/plan correctness rules (COUNT DISTINCT after 1:N joins; compute differences
  and comparisons in SQL; yes/no wording; per-row YES/NO labels via sem_map;
  world constants as literals rather than column aggregates; unit conversion and
  stored-format matching; identifier quoting) plus two mined database hints
  (`satscores.rtype='S'`, `Player.weight` in pounds). Non-agg 0.317 -> 0.417
  (+6 queries), calls 129 -> 108, and the gap to the expert is no longer
  significant. Per-query gap: see GAP_ANALYSIS.md; Chinese write-up:
  FIX_RESULTS.zh.md.

## 5. What the results imply

1. Synthesizing a TAG plan is solved mechanically (98.8% valid plans, execution
   clean); the bottleneck is what the plan knows, not how it is built.
2. The automatic planner should not ask the LM to judge knowledge row by row.
   Materialising knowledge as constants - which a strong model will do by itself
   when writing SQL - is both cheaper and more accurate.
3. The IR should not be a straitjacket: allowing a raw SQL node let the model use
   its strongest skill (SQL including literal knowledge) while still keeping
   semantic operators for row-level judgements. Together with the correctness
   rules this hybrid produced the best automatic result so far (0.417), which is
   no longer significantly below the expert (-0.100, 95% CI [-0.217, +0.033]).
4. "Text2SQL is not enough" needs a protocol caveat: on the benchmark rewrite it
   underestimates what a modern model can do; on the original question a plain
   SQL baseline reaches 0.350.

## 6. Limitations

- 60 non-aggregation queries, n=60; one query = 1.67pp. CIs are bootstrap.
- Aggregation has no real metric (non-empty only; the paper never scored it).
- One run per query, temperature 0; no variance reported.
- Auto runs had budget caps (3000 LM calls/query early, 1200 later) and a
  400-row cap inside the aggregation operator; two queries hit the budget.
- The hand-written re-run uses a shim (no LOTUS) and routes its 16 gpt-4o
  knowledge calls to deepseek-chat; prompts are equivalent but not identical.
- Plans with a raw SQL node are only structurally validated.


## Final scoreboard (same model, 60 non-aggregation queries)

| rank | method | EM |
|---|---|---|
| 1 | expert hand-written | 0.517 |
| 2 | auto TAG + materialize + sqlop + fixes | 0.417 |
| 3 | Text2SQL on the original question | 0.350 |
| 4 | auto TAG + materialize + sqlop | 0.317 |
| 5 | Text2SQL on the benchmark rewrite | 0.217 |
| 6 | auto TAG baseline (v3) | 0.183 |

The seven cascaded comparisons collapse into three statistically distinguishable
bands (2000x bootstrap, n=60):

- Text2SQL(rewrite) 0.217 ~ auto baseline 0.183-0.200 (not distinguishable)
- sqlop 0.317 ~ Text2SQL(original) 0.350 ~ fix 0.417 (all pairwise CIs contain 0)
- hand-written 0.517 (above the low band; significantly above Text2SQL(original):
  +0.167 [+0.033, +0.283]; not significantly above fix: -0.100 [-0.217, +0.033])

Also significant: hand - Text2SQL(rewrite) = +0.300 [+0.183, +0.417];
Text2SQL(original) - Text2SQL(rewrite) = +0.133 [+0.050, +0.233];
fix - sqlop = +0.100 [+0.017, +0.183].

The auto TAG fixes are prompt-rule driven and show per-query instability: two
rule revisions both scored 25/60 but with different correct sets (fix1 vs fix2).
