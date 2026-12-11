"""End-to-end demo: synthetic corpus -> template plans -> execution -> metrics."""
from __future__ import annotations

import sqlite3
import sys

from compile import planner, templates
from eval.harness import RunCtx, catalog_of, evaluate, operator_accuracy
from eval.synth_ds import build
from llm.client import CachedClient, MockClient

DB = "/root/tagc/data/tag.db"
Q = "/root/tagc/data/queries.json"


def main():
    qs = build(DB)
    conn = sqlite3.connect(DB)
    cat = catalog_of(conn)
    print("catalog:", {k: len(v) for k, v in cat.items()})
    llm = CachedClient(MockClient())
    ctx = RunCtx(conn, cat, llm)

    print("\n[1] operator-level accuracy (sem_filter 'is positive' vs construction GT)")
    print("   ", operator_accuracy(conn, llm))

    print("\n[2] template plans (auto-generated from query type)")
    rows, agg = evaluate(DB, Q, llm, ctx, templates.build)
    print("   ", agg)

    print("\n[3] planner guard: mock LLM returns garbage -> must be rejected")
    plan, report = planner.plan_with_llm("How many positive reviews?", cat, llm)
    print("    plan is None:", plan is None, "| report:", report["history"])

    print("\n[4] cache stats:", llm.stats())
    return 0


if __name__ == "__main__":
    sys.exit(main())
