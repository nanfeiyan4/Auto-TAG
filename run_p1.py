"""P1 experiment: can a real model synthesize valid TAG plans from NL?

Reported numbers (the whole point of this script):
  first_valid  - plan passed static checks on attempt 1
  final_valid  - plan passed after one repair round
  EM           - end-to-end exact match on the synthetic corpus
  lm_calls     - planner calls + semantic-operator calls (cost proxy)
  tokens       - real token usage when using the OpenAI-compatible client
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys

sys.path.insert(0, "/root/tagc")

from compile import planner
from eval.harness import RunCtx, _py, catalog_of
from exec.engine import run
from ir.typeck import check
from llm import env as envmod
from llm.client import CachedClient, MockClient, OpenAIClient


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="auto", choices=["auto", "mock", "openai"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--db", default="/root/tagc/data/tag.db")
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--max-repair", type=int, default=1)
    a = ap.parse_args()

    envmod.load_env()
    inner = MockClient() if a.llm == "mock" else OpenAIClient(model=a.model)
    llm = CachedClient(inner)
    print("model:", getattr(inner, "model", "?"), "| max_repair:", a.max_repair)

    conn = sqlite3.connect(a.db)
    cat = catalog_of(conn)
    ctx = RunCtx(conn, cat, llm)
    queries = json.load(open("/root/tagc/data/queries.json"))[: a.limit]

    rows = []
    for q in queries:
        before = llm.stats()["lm_calls"]
        plan, rep = planner.plan_with_llm(q["nl"], cat, llm, max_repair=a.max_repair)
        hist = rep["history"]
        first_ok = bool(hist and hist[0].get("parse_error") is None
                        and not hist[0].get("static_errors"))
        pred, exec_err, sem = None, None, 0
        if plan is not None:
            errors, info = check(plan, cat)
            sem = info["semantic_ops"]
            try:
                pred = _py(run(plan, ctx))
            except Exception as e:
                exec_err = "%s: %s" % (type(e).__name__, e)
        ok = False
        if q["metric"] == "exact" and pred is not None:
            if isinstance(q["gt"], list):
                ok = isinstance(pred, list) and list(map(str, pred)) == list(map(str, q["gt"]))
            else:
                ok = str(pred) == str(q["gt"])
        elif q["metric"] == "nonempty":
            ok = bool(pred) and len(str(pred)) > 10
        rows.append({"id": q["id"], "first_ok": first_ok, "valid": plan is not None,
                     "ok": ok, "pred": pred, "gt": q["gt"], "sem_ops": sem,
                     "lm": llm.stats()["lm_calls"] - before, "err": exec_err,
                     "attempts": rep["attempts"]})
        print("  %-3s first_ok=%-5s valid=%-5s ok=%-5s sem=%d lm=%-4d pred=%r gt=%r %s"
              % (q["id"], first_ok, plan is not None, ok, sem, rows[-1]["lm"],
                 pred, q["gt"], ("ERR " + exec_err) if exec_err else ""))

    n = len(rows)
    summ = {
        "first_valid_rate": round(sum(r["first_ok"] for r in rows) / n, 3),
        "final_valid_rate": round(sum(r["valid"] for r in rows) / n, 3),
        "em": round(sum(r["ok"] for r in rows) / n, 3),
        "lm_calls": sum(r["lm"] for r in rows),
        "avg_sem_ops": round(sum(r["sem_ops"] for r in rows) / n, 2),
    }
    print("\nsummary:", json.dumps(summ))
    print("cache:", llm.stats())
    if hasattr(inner, "usage"):
        print("tokens:", inner.usage)
    return 0 if summ["em"] > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
