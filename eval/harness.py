"""Evaluation harness: run queries, compare to ground truth, account for LM calls."""
from __future__ import annotations

import json
import sqlite3

from exec.engine import Ctx, run
from ir.typeck import check
from llm.client import CachedClient, lexicon_sentiment


def _py(v):
    """Convert numpy scalars to python natives so results are JSON/compare friendly."""
    try:
        import numpy as np
    except Exception:
        return v
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, list):
        return [_py(x) for x in v]
    return v


def catalog_of(conn):
    tabs = [r[0] for r in conn.execute(
        "select name from sqlite_master where type='table'").fetchall()]
    cat = {}
    for t in tabs:
        if t.startswith("gt_"):
            continue
        cat[t] = [d[1] for d in conn.execute('PRAGMA table_info("%s")' % t).fetchall()]
    return cat


def operator_accuracy(conn, llm):
    """Measure sem_filter('is positive') against construction-time labels."""
    import pandas as pd
    from exec import semops
    df = pd.read_sql_query("select review_id, text from reviews", conn)
    gt = dict(conn.execute("select review_id, label from gt_reviews").fetchall())
    outs = semops.sem_filter(df, "the review is positive", ["text"], llm)
    pred = set(outs["review_id"].tolist())
    tp = sum(1 for rid, lab in gt.items() if lab == "positive" and rid in pred)
    fp = sum(1 for rid, lab in gt.items() if lab != "positive" and rid in pred)
    fn = sum(1 for rid, lab in gt.items() if lab == "positive" and rid not in pred)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    acc = (tp + len([1 for rid, lab in gt.items() if lab != "positive" and rid not in pred]))
    return {"precision": round(prec, 3), "recall": round(rec, 3),
            "accuracy": round(acc / max(1, len(gt)), 3)}


def evaluate(db_path, queries_path, llm, ctx_conn, build_plan, verbose=True):
    queries = json.load(open(queries_path))
    rows = []
    for q in queries:
        plan = build_plan(q)
        pdict = plan.to_dict()
        errors, info = check(pdict, ctx_conn.catalog)
        lm0 = llm.stats()["lm_calls"]
        pred = run(pdict, ctx_conn) if not errors else None
        lm_calls = llm.stats()["lm_calls"] - lm0
        ok = False
        if q["metric"] == "exact":
            if isinstance(q["gt"], list) and isinstance(pred, list):
                ok = bool(list(map(int, pred)) == list(map(int, q["gt"])))
            else:
                ok = bool(_py(pred) == _py(q["gt"]))
        else:
            ok = bool(pred) and len(str(pred)) > 10
        rows.append({"id": q["id"], "type": q["type"], "capability": q["capability"],
                     "metric": q["metric"], "pred": _py(pred), "gt": _py(q["gt"]),
                     "ok": ok, "lm_calls": lm_calls, "sem_ops": info["semantic_ops"],
                     "static_errors": errors})
        if verbose:
            print("  %-3s %-12s sem_ops=%d lm_calls=%-4d ok=%-5s pred=%r"
                  % (q["id"], q["type"], info["semantic_ops"], lm_calls, ok, pred))
    n = len(rows)
    em = sum(1 for r in rows if r["ok"]) / n if n else 0.0
    return rows, {"em": round(em, 3), "n": n,
                  "lm_calls_total": sum(r["lm_calls"] for r in rows),
                  "sem_ops_avg": round(sum(r["sem_ops"] for r in rows) / max(1, n), 2)}


class RunCtx(Ctx):
    @property
    def catalog(self):
        return self._catalog

    @catalog.setter
    def catalog(self, v):
        self._catalog = v
