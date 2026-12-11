"""Show plan + per-node row counts for failing TAG-Bench queries."""
import sqlite3
import sys

sys.path.insert(0, "/root/tagc")

from compile import planner
from eval import tagbench as tb
from exec.engine import Ctx, run
from llm import env as envmod
from llm.client import CachedClient, OpenAIClient

envmod.load_env()
llm = CachedClient(OpenAIClient())
qs = {q["id"]: q for q in tb.load_queries()}

for qid in sys.argv[1:]:
    q = qs[qid]
    conn = sqlite3.connect(tb.db_path(q["db"]))
    ctx = Ctx(conn, tb.catalog(conn), llm)
    plan, rep = planner.plan_with_llm(q["nl"], ctx.catalog, llm)
    print("=" * 78)
    print("%s | %s | gt=%r" % (qid, q["type"], q["answer"][:80]))
    print("Q:", q["nl"][:170])
    trace = []
    try:
        out = run(plan, ctx, trace=trace) if plan else None
    except Exception as e:
        out = "EXEC ERROR %s: %s" % (type(e).__name__, e)
    for n in plan["nodes"]:
        rows = [t[2] for t in trace if t[0] == n["id"]]
        print("   %-4s %-11s -> %-7s %s" % (n["id"], n["op"],
              (rows[0] if rows else "-"), __import__("json").dumps(n["params"], ensure_ascii=False)[:110]))
    print("   PRED:", str(out)[:160])
