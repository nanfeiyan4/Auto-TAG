"""Run the synthesized-planner baseline on TAG-Bench (real BIRD data)."""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys

sys.path.insert(0, "/root/tagc")

from compile import examples as exm
from compile import db_hints
from compile import planner
from eval import profiler, tagbench as tb
from eval.harness import _py
from exec.engine import Ctx
from ir import optimize as optmod
from ir.typeck import check, check_loose
from llm import env as envmod
from llm.client import BudgetClient, BudgetExceeded, CachedClient, OpenAIClient


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="")
    ap.add_argument("--type", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-repair", type=int, default=1)
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default="/root/tagc/out_tagbench.json")
    ap.add_argument("--max-calls", type=int, default=3000)
    ap.add_argument("--optimize", action="store_true")
    ap.add_argument("--fewshot", action="store_true")
    ap.add_argument("--materialize", action="store_true")
    ap.add_argument("--sql-op", action="store_true")
    ap.add_argument("--fixes", action="store_true")
    a = ap.parse_args()

    envmod.load_env()
    budget = BudgetClient(OpenAIClient(model=a.model), a.max_calls)
    llm = CachedClient(budget)
    qs = tb.load_queries()
    if a.ids:
        want = {x.strip() for x in a.ids.split(",")}
        qs = [q for q in qs if q["id"] in want]
    if a.type:
        qs = [q for q in qs if q["type"].lower() == a.type.lower()]
    if a.limit:
        qs = qs[: a.limit]

    conns, ctxs, profs = {}, {}, {}

    def ctx_for(db):
        if db not in ctxs:
            conns[db] = sqlite3.connect(tb.db_path(db))
            ctxs[db] = Ctx(conns[db], tb.catalog(conns[db]), llm)
            profs[db] = profiler.profile_db(conns[db])
        return ctxs[db]

    rows = []
    done = {}
    if os.path.exists(a.out):
        try:
            done = {r["id"]: r for r in json.load(open(a.out))}
            print("resume: %d queries already done" % len(done))
        except Exception:
            done = {}
    cur_db = None
    for q in qs:
        if q["id"] in done:
            rows.append(done[q["id"]])
            continue
        if q["db"] != cur_db:          # free pandas caches when switching DB
            ctxs.clear()
            conns.clear()
            cur_db = q["db"]
            __import__("gc").collect()
        before = llm.stats()["lm_calls"]
        ctx = ctx_for(q["db"])
        budget.reset()
        try:
            plan, rep = planner.plan_with_llm(q["nl"], ctx.catalog, llm,
                                              max_repair=a.max_repair,
                                              profile=profs[q["db"]],
                                              examples=(exm.pick(q) or None) if a.fewshot else None,
                                              materialize=a.materialize,
                                              sql_op=a.sql_op,
                                              fixes=a.fixes,
                                              db_hint=db_hints.DB_HINTS.get(q["db"], ""))
        except BudgetExceeded:
            plan, rep = None, {"attempts": 0, "history": []}
        pred, err, sem, applied = None, None, 0, []
        if plan is not None:
            errors, info = check(plan, ctx.catalog)
            sem = info["semantic_ops"]
            run = __import__("exec.engine", fromlist=["run"]).run
            if a.optimize:
                plan, rep_opt = optmod.optimize(plan)
                applied = rep_opt["applied"]
            budget.reset()
            try:
                pred = _py(run(plan, ctx))
                if a.optimize and (pred is None or pred == "" or pred == []):
                    # empty result: retry with semantic predicates pushed below limit
                    plan2, rep2 = optmod.optimize(plan, semantic_pushdown=True)
                    if rep2["applied"]:
                        budget.reset()
                        alt = _py(run(plan2, ctx))
                        if alt not in (None, "", []):
                            pred, applied = alt, applied + rep2["applied"] + ["recovered_empty"]
            except BudgetExceeded:
                err = "budget_exceeded"
            except Exception as e:
                err = "%s: %s" % (type(e).__name__, e)
        pred_s = "" if pred is None else (str(pred) if not isinstance(pred, list)
                                          else ", ".join(str(x) for x in pred))
        cmp = tb.compare(q["type"], pred_s, q["answer"])
        rows.append({"id": q["id"], "db": q["db"], "type": q["type"],
                     "cap": q["capability"], "valid": plan is not None,
                     "pred": pred_s[:160], "gt": q["answer"][:120],
                     "cmp": cmp, "sem": sem, "err": err, "opt": applied[:6],
                     "lm": llm.stats()["lm_calls"] - before})
        json.dump(rows, open(a.out, "w"), indent=1, ensure_ascii=False)
        mark = "OK " if cmp["ok"] else "MISS"
        print("%s %-4s %-11s %-12s %-12s sem=%d lm=%-3d pred=%.60r gt=%.40r %s"
              % (mark, q["id"], q["type"], q["capability"], q["db"], sem, rows[-1]["lm"],
                 pred_s, q["answer"], ("ERR " + err) if err else ""))

    s = tb.summarize(rows)
    print("\n=== summary ===")
    for k, v in s.items():
        print("  %-12s %s" % (k, json.dumps(v)))
    json.dump(rows, open(a.out, "w"), indent=1, ensure_ascii=False)
    print("saved:", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
