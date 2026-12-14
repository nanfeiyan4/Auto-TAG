"""Same-model Text2SQL baseline, following TAG-Bench's own tag/text2sql.py.

Difference from the released script: the prompt is built on the fly from the
SQLite schema (the fresh tag_queries.csv has no text2sql_prompt column), and the
model is deepseek-chat instead of the local vLLM Llama endpoint. The question is
the "(TAG baseline) Text2SQL Input" column, exactly as the paper's baseline used.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sqlite3
import sys
import time

sys.path.insert(0, "/root/tagc")

from eval import tagbench as tb
from llm import env as envmod
from llm.client import CachedClient, OpenAIClient

envmod.load_env()

COMMENT = ("-- Using valid SQLite, answer the following questions for the tables provided above.")
SQL_PREFIX = re.compile(r"^\s*(select|with|pragma|insert|update|delete)\b", re.I)


def schema_prompt(conn):
    tabs = [r[0] for r in conn.execute(
        "select name from sqlite_master where type='table'").fetchall()]
    parts = []
    for t in tabs:
        if t == "sqlite_sequence":
            continue
        r = conn.execute("select sql from sqlite_master where type='table' and name=?",
                         (t,)).fetchone()
        if r and r[0]:
            parts.append(r[0])
    return "\n\n".join(parts)


def load_inputs(csv_path):
    out = {}
    for r in csv.DictReader(open(csv_path, encoding="utf-8-sig")):
        qid = (r.get("Query ID") or "").strip()
        if qid:
            out[qid] = (r.get("(TAG baseline) Text2SQL Input") or "").strip()
    return out


def extract_sql(raw):
    s = raw.strip()
    blocks = re.findall(r"```(?:sql)?\s*(.*?)```", s, re.S)
    if blocks:
        s = blocks[-1].strip()
    s = s.strip().rstrip(";").strip()
    if not SQL_PREFIX.match(s):
        s = "SELECT " + s
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="")
    ap.add_argument("--out", default="/root/tagc/out_text2sql.json")
    a = ap.parse_args()

    llm = CachedClient(OpenAIClient())
    qs = tb.load_queries()
    inputs = load_inputs(tb.CSV_PATH)
    if a.ids:
        want = {x.strip() for x in a.ids.split(",")}
        qs = [q for q in qs if q["id"] in want]

    schemas, conns = {}, {}
    rows, out = [], {}
    for q in qs:
        db = q["db"]
        if db not in conns:
            conns[db] = sqlite3.connect(tb.db_path(db))
            schemas[db] = schema_prompt(conns[db])
        prompt = ("%s\n\n%s\n-- %s\nSELECT "
                  % (schemas[db], COMMENT, inputs.get(q["id"], q["nl"])))
        tic = time.time()
        sql, err, pred = None, None, None
        try:
            raw = llm.complete(prompt, max_tokens=600)
            sql = extract_sql(raw)
            cur = conns[db].execute(sql)
            vals = [r[0] for r in cur.fetchall()]
            if isinstance(q["answer"], list):
                pred = ", ".join(str(v) for v in vals)
            else:
                pred = vals[0] if vals else None
        except Exception as e:
            err = "%s: %s" % (type(e).__name__, str(e)[:120])
        ps = "" if pred is None else (", ".join(str(v) for v in pred)
                                      if isinstance(pred, list) else str(pred))
        cmp = tb.compare(q["type"], ps, q["answer"])
        rows.append({"id": q["id"], "type": q["type"], "cap": q["capability"],
                     "pred": ps, "gt": q["answer"], "cmp": cmp,
                     "valid": err is None, "err": err, "sql": sql,
                     "latency": round(time.time() - tic, 1), "lm": 1})
        out[q["id"]] = rows[-1]
        print("%s %-4s %-12s pred=%.40r gt=%.28r %s" % (
            "OK " if cmp["ok"] else "MISS", q["id"], q["type"], ps, q["answer"],
            ("ERR " + err) if err else ""), flush=True)
        json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
    print("\n=== summary ===")
    for k, v in tb.summarize(rows).items():
        print("  %-12s %s" % (k, json.dumps(v)))


if __name__ == "__main__":
    main()
