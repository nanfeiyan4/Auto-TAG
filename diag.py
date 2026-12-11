"""Dump synthesized plans next to ground truth (planner calls are cached, so free)."""
import json
import sqlite3
import sys

sys.path.insert(0, "/root/tagc")

from compile import planner
from eval.harness import RunCtx, _py, catalog_of
from exec.engine import run
from llm import env as envmod
from llm.client import CachedClient, OpenAIClient

envmod.load_env()
llm = CachedClient(OpenAIClient())
conn = sqlite3.connect("/root/tagc/data/tag.db")
cat = catalog_of(conn)
ctx = RunCtx(conn, cat, llm)
qs = json.load(open("/root/tagc/data/queries.json"))

for q in qs:
    if q["id"] not in ("q2", "q3", "q4"):
        continue
    plan, rep = planner.plan_with_llm(q["nl"], cat, llm)
    print("=" * 70)
    print(q["id"], "|", q["nl"])
    print("gt:", q["gt"])
    for n in (plan or {}).get("nodes", []):
        print("   %-4s %-12s in=%-8s %s" % (n["id"], n["op"],
              ",".join(n.get("inputs", [])), json.dumps(n.get("params", {}), ensure_ascii=False)))
    try:
        print("pred:", _py(run(plan, ctx)) if plan else None)
    except Exception as e:
        print("EXEC ERROR:", type(e).__name__, e)
