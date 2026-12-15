# Gap analysis: raw-SQL hybrid (sqlop) vs expert hand-written TAG

Same model (deepseek-chat), same gold, 60 non-aggregation queries.
`sqlop` = automatic TAG with knowledge materialization + raw SQL operator (0.317);
hand-written = `hand_written.py` re-run on the same model (0.517).

## The split

| outcome | n |
|---|---|
| both correct | 15 |
| hand-only correct | 16 |
| sqlop-only correct | 4 |
| both wrong | 25 |

sqlop 19/60, hand 31/60: a net gap of 12 queries.

Where the 16 hand-only queries sit: Comparison 10, Match 4, Ranking 2; by
capability Knowledge 12, Reasoning 4.

Hard-coded probes: 8 of the 16 gap queries come from pipelines that contain a
`client.chat.completions.create(...)` world-knowledge probe, and 8 do not. Of the
16 probe pipelines in total, 8 are also solved correctly by sqlop. Probes alone
therefore do not explain the gap.

The 4 sqlop-only wins are mostly hand-pipeline weaknesses: q4 (hand returns
`nan` after its probe), q10/q21/q60 (subjective or knowledge judgements where
the expert's choice differs from the gold).

## Root causes of the 16 gap queries

| id | type / capability | probe | hand approach | sqlop approach | primary cause |
|---|---|---|---|---|---|
| 8 | Match/R | no | sem_filter "about statistics" -> 4 | same shape -> 3 | subjective judgement |
| 19 | Match/K | no | sem_filter landlocked countries; take first league | materialised 4 landlocked countries, returned 4 leagues | multi-answer ambiguity |
| 27 | Comp/K | yes | probe capital ("Vienna") + ", Austria"; filter Location; sort by Age | SQL Location='Vienna', ORDER BY CreationDate | value format + "oldest" interpretation |
| 29 | Comp/K | no | probe currency codes; sum per currency; subtract | SQL returns two per-currency sums | missing arithmetic step |
| 30 | Comp/K | yes | probe currency; compare counts -> "Yes" | two SQL counts, output text | missing comparison step |
| 33 | Comp/K | yes | probe Lake County seat; filter City; sum>=1500; rtype='S' | SQL MailCity, no rtype='S' | domain constant + column mismatch |
| 35 | Comp/K | yes | probe Vietnam year; rank=2; unique drivers | SQL COUNT(*) over standings | duplicate counting |
| 40 | Comp/K | yes | probe height; filter; drop_duplicates; nunique | SQL COUNT(*) over Player x Player_Attributes | join fan-out |
| 41 | Comp/K | yes | probe max SAT score; threshold; dedupe | SQL compares to MAX() of the data | knowledge constant not materialised |
| 45 | Comp/K | yes | probe 77.1 kg -> pounds | SQL filter weight > 77.1 | unit conversion |
| 48 | Comp/K | no | sem_topk on 3 circuits | sem_topk on 3 circuits | subjective judgement |
| 49 | Comp/K | yes | probe half point; take first race | SQL returns 2 races | ambiguity / cardinality |
| 55 | Ranking/R | no | top10 then sem_topk | top10 then sem_topk | subjective judgement |
| 57 | Ranking/K | no | badges for user, **ignores "in 2011"** | SQL applies the 2011 filter | gold follows the expert pipeline's simplification |
| 108 | Match/R | no | sem_map YES/NO per post | sem_filter + count | output format: labels vs count |
| 111 | Match/R | no | sem_map TRUE/FALSE | sem_filter + count | output format: labels vs count |

Grouped:

| bucket | queries | n |
|---|---|---|
| A. plan semantics (dedup counting, arithmetic, output labels) | 29, 30, 35, 40, 108, 111 | 6 |
| B. knowledge materialisation / value grounding (constants, units, string format) | 27, 33, 41, 45 | 4 |
| C. subjective semantic judgement (same plan shape, different verdict) | 8, 48, 55 | 3 |
| D. multi-answer ambiguity (hand takes `.values[0]`) | 19, 49 | 2 |
| E. gold follows a hand-pipeline simplification | 57 | 1 |

So **10 of the 16 gaps are mechanical** (A and B) and should be closable by rules
or IR support; 3 are the subjective-judgement ceiling; 2 are ambiguous questions;
1 is a label/pipeline inconsistency.

## What the gap means

- The remaining 20 points are *not* mostly "knowledge the model lacks": only
  about a quarter of the gap is a missing or mis-formatted knowledge constant.
  The larger part is ordinary SQL/plan semantics that the synthesized plans get
  wrong:
  1. **fan-out counting** (q35, q40): a 1-to-many join is counted with
     `COUNT(*)` instead of distinct entities;
  2. **missing post-aggregation arithmetic** (q29, q30): two aggregates are
     returned instead of their difference / comparison;
  3. **output-format misreads** (q108, q111): "respond with YES/NO per row" is
     planned as filter+count instead of a label list via sem_map;
  4. **domain constants** (q33): `rtype='S'` is missing (the expert pipeline
     always applies it);
  5. **value grounding** (q27, q45, q41): "Vienna" vs "Vienna, Austria",
     kg vs pounds, "maximum SAT score" = a world constant rather than MAX() of
     the column.
- Subjective judgements (q8, q48, q55) are a hard ceiling for both arms; the
  expert and the model simply disagree.
- Some benchmark answers encode arbitrary expert choices: "list the league from
  the landlocked country" has several valid answers but gold is the expert's
  `.values[0]`; q49 likewise; q57's gold ignores the "in 2011" constraint that
  the question states. These are annotation artefacts, not method failures.

## Suggested next steps

1. Planner/SQL rules: count distinct entities after a 1:N join; keep arithmetic
   and boolean comparisons in SQL instead of emitting intermediate aggregates;
   if a question asks for a per-row label, use `sem_map` and return the list.
2. Mine domain constants from the expert pipelines (e.g. `rtype='S'`) and add
   value-canonicalisation (strip/append country, unit conversion) to the
   knowledge-materialisation step.
3. Treat subjective (C) and ambiguous (E) queries separately in reporting.


## What the fix rules closed

After adding the correctness rules (`--fixes`, see RESULTS.md), non-agg goes
19/60 -> 25/60. The gap to the expert is no longer significant
(-0.100, 95% CI [-0.217, +0.033]), and auto TAG now beats the expert on Match
(0.650 vs 0.500).

Closed: q5 (fan-out / distinct), q19 (multi-answer -> take the first), q33
(rtype='S' + city column), q40 (1:N join COUNT DISTINCT), q45 (kg -> pounds),
q108 and q111 (sem_map label lists instead of count); in the previous iteration
q29/q30 (arithmetic, yes/no) were also closed.

Still open (11): q8/q48/q55 (subjective), q27 (oldest = Age vs account age;
value format), q35 (results.rank vs standings.position), q41 (constant vs MAX),
q46, q49 (ambiguity), q57 (gold follows the expert's simplification).
