"""LLM planner: natural language -> logical IR (JSON), with static guard + repair."""
from __future__ import annotations

import json
import re

from ir.ops import SPECS
from ir.typeck import check, check_loose

OPS_DOC = """ops (params are mandatory unless marked ?):
scan      {table}
filter    {where:[{col,op,val}]}          op in ==,!=,>,>=,<,<=,in,contains
          {where:[{col,op:"in",ref:"<node id>"}]}   semi-join against a value set
project   {columns:[...]}
join      {right:<table> | right_ref:<node id>, on:[[left_col,right_col]], how?}
distinct  {columns:[col]}                    unique values of those columns
group_count {by:[col], name?:"count"}
count     {}
sort      {by:[{col,desc?}]}
limit     {k}
sem_filter {predicate:"<natural language>", columns:[col]}   keep rows the LM says yes to
sem_topk  {criterion:"<natural language>", columns:[col], k}
sem_map   {instruction:"<task>", columns:[col], out:"<new_col>"}
sem_agg   {instruction:"<task>", columns:[col], method?:"single"}
output    {col?, as?:"scalar"|"list"|"text"}"""

SQL_OP_DOC = """
sql       {sql:"SELECT ..."}     raw SQLite SELECT, a source node (no inputs).
          Use when the whole retrieval is expressible as SQL; knowledge constants
          may be inlined as literals."""
FIXES_RULE = """
11. SQL / PLAN CORRECTNESS (apply whenever you write a sql node or pick the output):
  (a) COUNT DISTINCT: if a join is one-to-many (e.g. Player -> Player_Attributes,
      users -> badges, comments -> posts), count DISTINCT entities
      (COUNT(DISTINCT ...)), never COUNT(*).
  (b) ARITHMETIC: if the question asks for a difference, ratio, average or a
      yes/no comparison ("is X greater than Y?"), compute it inside SQL
      (SELECT a - b, CASE WHEN ...) and output that single value; do not return
      the intermediate aggregates.
  (b2) YES/NO QUESTIONS: if the question asks "Is it true that ..." / "Does it ...",
      the final answer must be the word "Yes" or "No" (match the question's
      wording), not 1/0. Do the comparison inside SQL with CASE WHEN ... THEN
      'Yes' ELSE 'No' END.
  (c) PER-ROW LABELS: if the question says "respond with YES/NO" or "TRUE/FALSE"
      for each row, use sem_map and output the list of labels; do NOT turn it
      into filter + count.
  (d) WORLD CONSTANTS: phrases like "the maximum SAT score", "the year the
      Vietnam war ended", "the median age in America", "the second-largest
      reserve currency" are real-world facts: write the literal value you know.
      NEVER replace them with an aggregate (MAX/MIN/AVG/COUNT) of a column.
  (e) UNITS AND STORED FORMATS: look at the sampled values. Convert units when
      the question's unit differs from the stored one (kg vs pounds). For a
      city/person field stored as "X, Country", match the stored format
      (e.g. LIKE '%City%') rather than a bare name. For "first names are Adam"
      match the first token exactly (player_name LIKE 'Adam %' or = 'Adam'),
      not a substring match.
  (f) QUOTING: SQLite identifiers that contain spaces or parentheses must be
      double-quoted, e.g. "Enrollment (K-12)".
"""

SQL_OP_RULE = """
10. RAW SQL OPTION. You may emit a source node of op "sql" with a complete
    SQLite SELECT statement, and then (optionally) continue with IR operators
    such as sem_filter / sem_topk / output. Prefer sql when the retrieval is
    purely relational (joins, filters, IN lists from world knowledge, grouping).
    Prefer scan+ops when you need several semantic operators. Column names of
    a sql node are whatever your SELECT produces."""

KNOWLEDGE_RULE = """
9. KNOWLEDGE MATERIALIZATION (IMPORTANT). For facts that are NOT in the database
   but that you know (a person's height, a country's former name, which cities
   are in Silicon Valley, which nationalities are Asian), write the resolved
   literals directly into a filter: {"col":"City","op":"in","val":[...]} or
   {"col":"height","op":">","val":178}. Never use sem_filter for these facts;
   sem_filter only handles row-level judgements that cannot be enumerated.
   If you must resolve a set, give the complete list of common values.
"""

RULES = """Rules:
1. Emit ONLY JSON: {"nodes":[{"id":"n1","op":"scan","inputs":[],"params":{...}}, ...]}.
2. ids are n1,n2,... and every input must reference an EARLIER id.
3. The last node must be op=output.
4. Never invent tables or columns; use only those in the schema.
5. Use sem_* ONLY for predicates/rankings that SQL cannot express
   (sentiment, "classic", "most technical", "sarcastic", summaries).
   Keep the semantic operator set minimal: fewer semantic steps = lower cost.
6. Reduce rows with relational filters BEFORE a sem_* operator when possible.
6b. When a semantic predicate applies to a DIMENSION (a county name, a city, a
    category), do NOT judge it row by row. Instead: project the dimension,
    distinct it, sem_filter the distinct values, then filter the fact table with
    {"col": ..., "op": "in", "ref": "<sem_filter node>"}. That is cheaper and it
    matches the set semantics of the question.
6c. Join two independently filtered branches with right_ref, not by joining a
    filtered branch to a whole table.
7. Counting: count -> output {col:"count", as:"scalar"}.
8. No prose, no markdown fences."""


def schema_block(catalog):
    return "\n".join("TABLE %s(%s)" % (t, ", ".join(c)) for t, c in catalog.items())


EXAMPLES = [
    ("How many reviews are there for the book \"Deep Systems\"?",
     {"nodes": [
         {"id": "n1", "op": "scan", "inputs": [], "params": {"table": "reviews"}},
         {"id": "n2", "op": "join", "inputs": ["n1"],
          "params": {"right": "books", "on": [["book_id", "book_id"]]}},
         {"id": "n3", "op": "filter", "inputs": ["n2"],
          "params": {"where": [{"col": "title", "op": "==", "val": "Deep Systems"}]}},
         {"id": "n4", "op": "count", "inputs": ["n3"], "params": {}},
         {"id": "n5", "op": "output", "inputs": ["n4"],
          "params": {"col": "count", "as": "scalar"}}]}),
    ("How many positive reviews does the book \"Deep Systems\" have?",
     {"nodes": [
         {"id": "n1", "op": "scan", "inputs": [], "params": {"table": "reviews"}},
         {"id": "n2", "op": "join", "inputs": ["n1"],
          "params": {"right": "books", "on": [["book_id", "book_id"]]}},
         {"id": "n3", "op": "filter", "inputs": ["n2"],
          "params": {"where": [{"col": "title", "op": "==", "val": "Deep Systems"}]}},
         {"id": "n4", "op": "sem_filter", "inputs": ["n3"],
          "params": {"predicate": "the review is positive", "columns": ["text"]}},
         {"id": "n5", "op": "count", "inputs": ["n4"], "params": {}},
         {"id": "n6", "op": "output", "inputs": ["n5"],
          "params": {"col": "count", "as": "scalar"}}]}),
]


def make_prompt(nl, catalog, profile=None, examples=None, materialize=False,
                sql_op=False, fixes=False, db_hint=""):
    schema = profile if profile else schema_block(catalog)
    rules = RULES + (KNOWLEDGE_RULE if materialize else "") + (SQL_OP_RULE if sql_op else "")
    if fixes:
        rules += FIXES_RULE
        if db_hint:
            rules += "\nDatabase hint (mined from expert pipelines): " + db_hint
    ops = OPS_DOC + (SQL_OP_DOC if sql_op else "")
    parts = ["Tables (column types and sampled values):", schema, "",
             "Available operators:", ops, "", rules, ""]
    for q, plan in (examples if examples is not None else EXAMPLES):
        parts.append("Question: %s\nPlan: %s" % (q, json.dumps(plan, ensure_ascii=False)))
        parts.append("")
    parts.append("Question: %s\nPlan:" % nl)
    return "\n".join(parts)


def planner_system():
    return "You are a query planner for a system that mixes SQL with LM operators."


def parse_plan(raw):
    s = (raw or "").strip()
    s = re.sub(r"^```(?:json)?", "", s).strip()
    s = re.sub(r"```$", "", s).strip()
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        return None, "no JSON object found"
    try:
        d = json.loads(m.group(0))
    except Exception as e:
        return None, "invalid JSON: %s" % (e,)
    if not isinstance(d, dict) or not isinstance(d.get("nodes"), list) or not d["nodes"]:
        return None, "missing nodes list"
    for n in d["nodes"]:
        if not isinstance(n, dict) or not {"id", "op"} <= set(n):
            return None, "node missing id/op"
    return d, None


def plan_with_llm(nl, catalog, llm, max_repair=1, verbose=False, profile=None,
                  examples=None, materialize=False, sql_op=False, fixes=False,
                  db_hint=""):
    prompt = make_prompt(nl, catalog, profile, examples, materialize, sql_op,
                         fixes, db_hint)
    history = []
    for attempt in range(max_repair + 1):
        raw = llm.complete(prompt, system=planner_system(), max_tokens=900)
        plan, err = parse_plan(raw)
        if plan is None:
            history.append({"attempt": attempt + 1, "parse_error": err, "raw": raw[:200]})
            prompt = prompt + "\n\nYour previous output was invalid (%s). Return JSON only." % err
            continue
        if any(n["op"] == "sql" for n in plan["nodes"]):
            errors, info = check_loose(plan, catalog)
        else:
            errors, info = check(plan, catalog)
        history.append({"attempt": attempt + 1, "parse_error": None, "static_errors": errors})
        if not errors:
            return plan, {"attempts": attempt + 1, "history": history, "info": info}
        prompt = (prompt + "\n\nYour previous plan failed static checks: %s. Fix it and return JSON only."
                  % "; ".join(errors))
    return None, {"attempts": max_repair + 1, "history": history}
