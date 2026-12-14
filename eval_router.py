"""Evaluate routing rules between the Text2SQL arm and the synthesized-TAG arm.

TAG arm comes from stored results (results/v3_joinfix.json); the SQL arm is run
on the original question (the realistic setting, no benchmark rewrite). PASS
--sql-source rewrite reuses the stored Text2SQL run (which used the Text2SQL
Input column) to reproduce the benchmark protocol.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys

sys.path.insert(0, "/root/tagc")

from eval import tagbench as tb
from llm import env as envmod
from llm.client import CachedClient, OpenAIClient
from run_text2sql import extract_sql, load_inputs, schema_prompt

envmod.load_env()


def _by_id(obj):
    if isinstance(obj, dict):
        return {str(k): v for k, v in obj.items()}
    return {str(r["id"]): r for r in obj}


def nonempty(x):
    return x is not None and len(str(x).strip()) > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sql-source", choices=["query", "rewrite"], default="query")
    ap.add_argument("--out", default="/root/tagc/out_router.json")
    a = ap.parse_args()

    qs = tb.load_queries()
    tag = _by_id(json.load(open("results/v3_joinfix.json")))
    tstore = _by_id(json.load(open("results/text2sql_deepseek.json")))
    inputs = load_inputs(tb.CSV_PATH)
    llm = CachedClient(OpenAIClient())

    conns, schemas, sqlarm = {}, {}, {}
    for q in qs:
        db = q["db"]
        if db not in conns:
            conns[db] = sqlite3.connect(tb.db_path(db))
            schemas[db] = schema_prompt(conns[db])
        if a.sql_source == "rewrite":
            sqlarm[q["id"]] = tstore[q["id"]]["pred"]
            continue
        question = q["nl"]
        prompt = ("%s\n\n-- Using valid SQLite, answer the following questions for the tables "
                  "provided above.\n-- %s\nSELECT " % (schemas[db], question))
        try:
            raw = llm.complete(prompt, max_tokens=600)
            sql = extract_sql(raw)
            vals = [r[0] for r in conns[db].execute(sql).fetchall()]
            pred = ", ".join(str(v) for v in vals) if isinstance(q["answer"], list) else \
                (str(vals[0]) if vals else "")
            sqlarm[q["id"]] = pred
        except Exception:
            sqlarm[q["id"]] = ""

    for r in tag.values(): r["cmp"] = tb.compare(r["type"], r["pred"], r["gt"])
    ids60 = [q["id"] for q in qs if q["type"] != "Aggregation"]
    tagok = lambda i: tag[i]["cmp"]["ok"]

    def ok_of(pred, i):
        q = [x for x in qs if x["id"] == i][0]
        return tb.compare(q["type"], pred, q["answer"])["ok"]

    def rule(sqlnonempty_ok, name):
        right = 0
        for i in ids60:
            pick_sql = nonempty(sqlarm[i]) if sqlnonempty_ok is None else (
                True if nonempty(sqlarm[i]) else False)
            # two rules: prefer SQL when nonempty; else fall back to TAG
            chosen = sqlarm[i] if (nonempty(sqlarm[i]) and sqlnonempty_ok is not False) else tag[i]["pred"]
            right += ok_of(chosen, i)
        print("  %-40s %2d/60 = %.3f" % (name, right, right / 60))

    print("SQL arm (%s) non-agg: %d/60 = %.3f" % (
        a.sql_source, sum(1 for i in ids60 if ok_of(sqlarm[i], i)), sum(1 for i in ids60 if ok_of(sqlarm[i], i)) / 60))
    print("TAG arm (v3)  non-agg: %d/60 = %.3f" % (sum(1 for i in ids60 if tagok(i)), sum(1 for i in ids60 if tagok(i)) / 60))
    print("oracle union: %d/60" % sum(1 for i in ids60 if tagok(i) or ok_of(sqlarm[i], i)))
    print("rules (choose SQL when its answer is non-empty, else TAG):")
    rule(True, "SQL(nonempty) else TAG  [the router]")
    print("rule (choose TAG when its answer is non-empty, else SQL):")
    right = 0
    for i in ids60:
        chosen = tag[i]["pred"] if nonempty(tag[i]["pred"]) else sqlarm[i]
        right += ok_of(chosen, i)
    print("  %-40s %2d/60 = %.3f" % ("TAG(nonempty) else SQL", right, right / 60))

    rows = {}
    for q in qs:
        i = q["id"]
        pick_sql = nonempty(sqlarm[i])
        rows[i] = {"id": i, "type": q["type"], "cap": q["capability"],
                   "sql_pred": sqlarm[i], "tag_pred": tag[i]["pred"],
                   "chose": "sql" if pick_sql else "tag",
                   "pred": sqlarm[i] if pick_sql else tag[i]["pred"],
                   "gt": q["answer"]}
    json.dump(rows, open(a.out, "w"), indent=1, ensure_ascii=False)
    print("saved", a.out)


if __name__ == "__main__":
    main()
