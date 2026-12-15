# TAG compiler (skeleton)

Automatic Table-Augmented Generation: given a natural-language question and a
database, compile an executable plan that mixes relational operators (exact
computation in the DB) with semantic operators (LM reasoning/knowledge), then
generate the answer.

The paper (Biswal & Patel et al., CIDR'25) proves the *hand-written* TAG
pipeline works (55% exact match on 60 queries) and leaves `syn` open. This repo
attacks exactly that gap.

## Layout

```
ir/ops.py          logical IR: operator specs + Plan builder (JSON-serializable)
ir/typeck.py       static guard: arity, table/column grounding, semantic chain length
compile/templates.py  type-conditioned plans (slot filling) -- the P1 baseline
compile/planner.py    LLM -> IR JSON, with static validation + repair loop
exec/semops.py     sem_filter / sem_topk / sem_map / sem_agg (pandas, dedup, batch)
exec/engine.py     IR interpreter (scan/filter/join/group_count/count/sort/limit)
exec/sqludf.py     P0: the same semantics as SQLite UDFs (paper Figure 1 form)
eval/synth_ds.py   synthetic corpus with construction-time ground truth
eval/harness.py    metrics: EM, operator accuracy, LM call accounting
llm/client.py      LLMClient / CachedClient / OpenAIClient / MockClient
demo.py            end-to-end run on the synthetic corpus
tests/             8 tests, all offline (no network, no API key)
```

## Quickstart

```
cd /root/tagc
.venv/bin/python -m pytest tests -q          # offline
.venv/bin/python demo.py                     # offline, uses MockClient
```

Switch to a real model (DeepSeek is OpenAI-compatible):

```
export OPENAI_API_KEY=sk-...
export OPENAI_BASE_URL=https://api.deepseek.com/v1
export TAG_MODEL=deepseek-chat
```

## Three design decisions worth keeping

1. **The IR is the contract, not SQL.** `syn` emits a JSON DAG over a small
   operator set; a static checker grounds every column against the catalog
   before execution. This is what makes "compile then repair" possible, and it
   is what an agent-with-tools cannot give you (no diff, no static check).
2. **Content-addressed LM cache.** The cache key is (model, system, prompt,
   temperature). It makes best-of-N affordable and, more importantly, makes
   ablations comparable: two variants can share the same operator verdicts, so
   you compare plans and not two random variables.
3. **dedup before calling the LM.** `sem_filter`/`sem_topk` pass DISTINCT row
   texts. This is the paper's unwritten optimization (their appendix pipelines
   do `unique()` by hand) and it is a first-class ablation switch.

## Metrics

| metric | why |
|---|---|
| EM vs ground truth | plan-level correctness |
| operator accuracy (precision/recall) | separates "bad plan" from "bad judgement" |
| LM calls per query | cost; the honest denominator for a TAG system |
| semantic chain length | the hypothesis: accuracy ~ p^k, so minimize k |
| static errors / repair rounds | synthesis feasibility |

## Roadmap

- P0 `exec/sqludf.py`: done (UDF form + prefetch pass, equivalence-tested).
- P1 planner: LLM emits IR, typeck guards, one repair round. Needs a real model
  to measure first-pass validity.
- P2 optimizer: predicate pushdown, dedup, top-k truncation, small-model cascade.
- P3 benchmarks: TAG-Bench (80 queries, needs manual download: GitHub is flaky
  from this host), plus a second domain to test generalization.

## Environment notes

- Host: Ubuntu 24.04, 4 vCPU, 8 GB RAM, 2 GB swap, no GPU (API models only).
- No outbound access to GitHub (times out); pypi works via mirrors.aliyun.com.
- Files here are ASCII only: the local edit pipeline (PowerShell -> ssh) drops
  non-ASCII characters, so all comments/docstrings are English.


## Documentation

- `RESULTS.md` - every number we produced, arm by arm
- `ANALYSIS.zh.md` - Chinese version of ANALYSIS.md
- `ANALYSIS.md` - why automatic TAG started behind Text2SQL and hand-written,
  why original-question Text2SQL wins, and what each improvement bought
- `GAP_ANALYSIS.zh.md` - Chinese version of GAP_ANALYSIS.md
- `FIX_RESULTS.zh.md` - Chinese write-up of the correctness-fix experiment (0.317 -> 0.417)
- `GAP_ANALYSIS.md` - where sqlop still loses to the expert, query by query
- `results/` - per-query records for every arm (predictions, gold, calls, errors)
