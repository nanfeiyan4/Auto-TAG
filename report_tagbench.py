"""Turn out_tagbench_full.json into the comparison table + error attribution."""
from __future__ import annotations

import collections
import json
import sys

sys.path.insert(0, "/root/tagc")
from eval import tagbench as tb

ROWS = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "/root/tagc/out_tagbench_full.json"))
for r in ROWS:
    r["cmp"] = tb.compare(r["type"], r["pred"], r["gt"])


def err_kind(r):
    if not r["valid"]:
        return "plan_invalid"
    if r["err"]:
        return "exec_error"
    if r["pred"] == "":
        return "empty_result"
    if r["cmp"]["ok"]:
        return "ok"
    if r["type"] == "Ranking" and not r["cmp"].get("set_ok"):
        return "ranking_wrong_set"
    if r["type"] == "Ranking":
        return "ranking_wrong_order"
    return "answer_mismatch"


for r in ROWS:
    r["kind"] = err_kind(r)

print("%-6s %-12s %-10s %5s %6s %6s %8s" % ("group", "type", "capability", "n", "acc", "valid", "lm/query"))
print("-" * 62)


def line(label, rs):
    n = len(rs)
    if not n:
        return
    acc = sum(1 for r in rs if r["cmp"]["ok"]) / n
    val = sum(1 for r in rs if r["valid"]) / n
    lm = sum(r["lm"] for r in rs) / n
    print("%-6s %-12s %-10s %5d %6.3f %6.3f %8.0f" % (label, rs[0]["type"], rs[0]["cap"], n, acc, val, lm))


for t in ["Match", "Comparison", "Ranking", "Aggregation"]:
    for c in ["Knowledge", "Reasoning"]:
        line("", [r for r in ROWS if r["type"] == t and r["cap"] == c])
line("ALL", ROWS)
print()
print("by capability:")
for c in ["Knowledge", "Reasoning"]:
    rs = [r for r in ROWS if r["cap"] == c]
    print("  %-10s n=%2d acc=%.3f lm/q=%.0f" % (c, len(rs),
          sum(1 for r in rs if r["cmp"]["ok"]) / len(rs), sum(r["lm"] for r in rs) / len(rs)))
print()
print("error attribution:")
cnt = collections.Counter(r["kind"] for r in ROWS)
for k, v in cnt.most_common():
    print("  %-20s %2d (%.0f%%)" % (k, v, 100.0 * v / len(ROWS)))
print()
print("cost: total LM calls=%d, mean=%.0f, p90=%.0f, max=%d"
      % (sum(r["lm"] for r in ROWS), sum(r["lm"] for r in ROWS) / len(ROWS),
         sorted(r["lm"] for r in ROWS)[int(0.9 * len(ROWS))], max(r["lm"] for r in ROWS)))
