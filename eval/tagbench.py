"""TAG-Bench adapter: real BIRD databases + the 80 released queries.

Answer formats in tag_queries.csv:
  Match / Comparison : scalar string ('54', 'ymihere', '(562) 944-0033')
  Ranking            : comma-separated ordered list
  Aggregation        : empty (the paper never scored these)
"""
from __future__ import annotations

import csv
import os
import sqlite3

import glob as _glob

DB_ROOT = os.environ.get("TAG_BIRD_ROOT", "/root/tagbench/bird/dev_20240627/dev_databases")
_cands = (["/root/tagbench/TAG-Bench-main/tag_queries.csv",
           "/root/tagbench/tag_queries.csv"]
          + _glob.glob("/root/tagbench/**/tag_queries.csv", recursive=True))
CSV_PATH = next((c for c in _cands if os.path.exists(c)), _cands[0])


def db_path(name):
    return os.path.join(DB_ROOT, name, name + ".sqlite")


def catalog(conn):
    cat = {}
    tabs = [r[0] for r in conn.execute(
        "select name from sqlite_master where type='table'").fetchall()]
    for t in tabs:
        if t.startswith("gt_") or t.startswith("sqlite_"):
            continue
        cat[t] = [d[1] for d in conn.execute('PRAGMA table_info("%s")' % t).fetchall()]
    return cat


def load_queries(csv_path=CSV_PATH):
    out = []
    with open(csv_path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            qid = (r.get("Query ID") or "").strip()
            if not qid:
                continue
            out.append({
                "id": qid,
                "db": (r.get("DB used") or "").strip(),
                "type": (r.get("Query type") or "").strip(),
                "capability": (r.get("Knowledge/Reasoning Type") or "").strip(),
                "nl": (r.get("Query") or "").strip(),
                "answer": (r.get("Answer") or "").strip(),
            })
    return out


def norm(s):
    return " ".join(str(s if s is not None else "").strip().lower().split())


def _num(s):
    try:
        return float(str(s).replace(",", "").replace("$", "").strip())
    except Exception:
        return None


def _split_list(s):
    s = str(s).strip()
    if not s:
        return []
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1]
    parts = [p.strip().strip("'\"") for p in s.split(",")]
    return [p for p in parts if p]


def compare(qtype, pred, gt):
    """Return dict with the metrics we can defend for this query type."""
    res = {"ok": False, "metric": ""}
    if qtype == "Aggregation":
        text = "" if pred is None else str(pred)
        res["metric"] = "nonempty"
        res["ok"] = len(text) > 20
        res["len"] = len(text)
        return res
    if qtype == "Ranking":
        p = _split_list(pred)
        g = _split_list(gt)
        pn = [norm(x) for x in p]
        gn = [norm(x) for x in g]
        res["metric"] = "em_ordered"
        res["ok"] = pn == gn and len(gn) > 0
        res["top1_ok"] = bool(pn and gn and pn[0] == gn[0])
        res["set_ok"] = set(pn) == set(gn)
        res["jaccard"] = (len(set(pn) & set(gn)) / len(set(pn) | set(gn))
                          if (set(pn) | set(gn)) else 0.0)
        res["n_pred"], res["n_gt"] = len(pn), len(gn)
        return res
    p, g = norm(pred), norm(gt)
    res["metric"] = "exact"
    if p == g and g:
        res["ok"] = True
        return res
    # gold is sometimes a JSON/python list even for Match/Comparison
    if g and (g[0] in "[(" or "," in g):
        pl = [norm(x) for x in _split_list(pred)]
        gl = [norm(x) for x in _split_list(gt)]
        if gl and pl == gl:
            res["metric"] = "list"
            res["ok"] = True
            return res
    fp, fg = _num(p), _num(g)
    if fp is not None and fg is not None:
        res["metric"] = "numeric"
        res["ok"] = abs(fp - fg) <= max(1e-6, 0.01 * abs(fg))
    return res


def summarize(rows):
    by_type = {}
    for r in rows:
        by_type.setdefault(r["type"], []).append(r)
    out = {}
    for t, rs in by_type.items():
        n = len(rs)
        out[t] = {
            "n": n,
            "acc": round(sum(1 for r in rs if r["cmp"]["ok"]) / n, 3),
            "lm": round(sum(r["lm"] for r in rs) / n, 1),
        }
    n = len(rows)
    out["ALL"] = {"n": n, "acc": round(sum(1 for r in rows if r["cmp"]["ok"]) / n, 3),
                  "lm": round(sum(r["lm"] for r in rows) / n, 1),
                  "valid_rate": round(sum(1 for r in rows if r["valid"]) / n, 3)}
    return out
