"""Static plan optimizer for the TAG IR.

Rules (safe subset first):
  R1 dead-code elimination      - only nodes on the path to the output survive
  R2 filter merging             - adjacent relational filters collapse into one
  R3 relational pushdown        - a filter moves below sort / limit / semantic ops,
                                  because pure row selection is cheaper the earlier it runs
  R4 semantic pushdown (opt-in) - sem_filter moves below sort / limit; only used when the
                                  un-pushed plan yields an empty result (the classic
                                  'sort -> limit 1 -> filter' inversion)
"""
from __future__ import annotations

# operators that keep every input column, so a filter can cross them safely
COLUMN_PRESERVING = {"sort", "limit", "sem_filter", "sem_topk", "sem_map"}


def linear_order(plan):
    """Return nodes from scan to output if the plan is a simple chain, else None."""
    nodes = {n["id"]: n for n in plan["nodes"]}
    cur = plan["nodes"][-1]
    order, seen = [], set()
    while cur is not None:
        if cur["id"] in seen:
            return None
        seen.add(cur["id"])
        if len(cur.get("inputs", [])) > 1:
            return None
        order.append(cur)
        if not cur.get("inputs"):
            break
        cur = nodes.get(cur["inputs"][0])
        if cur is None:
            return None
    order.reverse()
    return order if order and order[0]["op"] == "scan" else None


def _branches(plan):
    for n in plan["nodes"]:
        if n.get("params", {}).get("right_ref"):
            return True
        for w in n.get("params", {}).get("where", []) or []:
            if isinstance(w, dict) and "ref" in w:
                return True
    return False


def optimize(plan, semantic_pushdown: bool = False):
    if _branches(plan):
        return plan, {"applied": [], "note": "branching plan: skipped"}
    order = linear_order(plan)
    if order is None:
        return plan, {"applied": [], "note": "branching plan: skipped"}

    applied = []
    merged = []
    for n in order:                                   # R2
        if n["op"] == "filter" and merged and merged[-1]["op"] == "filter":
            prev = merged[-1]
            merged[-1] = {"id": prev["id"], "op": "filter", "inputs": prev["inputs"],
                          "params": {"where": prev["params"]["where"]
                                     + n["params"]["where"]}}
            applied.append("merge_filters")
        else:
            merged.append({"id": n["id"], "op": n["op"], "inputs": n["inputs"],
                           "params": n["params"]})

    movable = {"filter"} | ({"sem_filter"} if semantic_pushdown else set())
    for _ in range(6):                                # R3 / R4
        moved = False
        for i in range(1, len(merged)):
            n, prev = merged[i], merged[i - 1]
            if n["op"] in movable and prev["op"] in COLUMN_PRESERVING \
                    and prev["op"] not in movable:
                merged[i - 1], merged[i] = n, prev
                moved = True
                applied.append("pushdown:" + n["op"])
        if not moved:
            break

    nodes = []                                        # renumber as a clean chain
    for k, n in enumerate(merged, 1):
        nodes.append({"id": "n%d" % k, "op": n["op"],
                      "inputs": [nodes[-1]["id"]] if nodes else [],
                      "params": n["params"]})
    return {"nodes": nodes}, {"applied": applied,
                              "before": [n["op"] for n in order],
                              "after": [n["op"] for n in nodes]}
