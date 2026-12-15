"""IR ????????? pandas/SQLite?????? LM?"""
from __future__ import annotations

import pandas as pd

from exec import semops


class Ctx:
    def __init__(self, conn, catalog, llm):
        self.conn = conn
        self.catalog = catalog
        self.llm = llm
        self._tables = {}
        self.lm_calls = 0
        self.repairs = []
        self.n_joins = 0

    def table(self, name: str) -> pd.DataFrame:
        if name not in self._tables:
            self._tables[name] = pd.read_sql_query('select * from "%s"' % name, self.conn)
        return self._tables[name].copy()


OPS = {
    "==": lambda s, v: s == v,
    "!=": lambda s, v: s != v,
    ">": lambda s, v: s > v,
    ">=": lambda s, v: s >= v,
    "<": lambda s, v: s < v,
    "<=": lambda s, v: s <= v,
    "in": lambda s, v: s.isin(v),
    "contains": lambda s, v: s.astype(str).str.contains(str(v), case=False, regex=False),
}


def _fuzzy_mask(df, c):
    if "ref" in c or "val" not in c:
        return None, None
    """Value-grounding repair: the planner often guesses a literal that differs only
    in case, whitespace, numeric type, or is a substring of the stored value."""
    col = df[c["col"]]
    vals = c["val"] if isinstance(c["val"], list) else [c["val"]]
    low = col.astype(str).str.strip().str.lower()
    wanted = [str(v).strip().lower() for v in vals]
    for name, mask in (
        ("casefold", low.isin(wanted)),
        ("numeric", pd.to_numeric(col, errors="coerce").isin(
            [float(v) for v in vals if _isnum(v)]) ),
        ("substring", col.astype(str).str.contains(
            str(vals[0]).strip(), case=False, regex=False, na=False)),
    ):
        if mask.any():
            return mask, name
    return None, None


def _isnum(v):
    try:
        float(v)
        return True
    except Exception:
        return False


def _apply_where(df, where, ctx=None, results=None):
    out = df
    for c in where:
        if "ref" in c:
            # semi-join: values come from another node (expert idiom
            # distinct -> sem_filter -> isin back)
            src = (results or {}).get(c["ref"])
            if src is None:
                raise ValueError("ref %r not evaluated" % c["ref"])
            vals = src[src.columns[0]].tolist() if hasattr(src, "columns") else list(src)
            out = out[out[c["col"]].isin(vals)]
            continue
        fn = OPS.get(c.get("op"))
        if fn is None:
            raise ValueError("unsupported op %r" % c.get("op"))
        out = out[fn(out[c["col"]], c["val"])]
    out = out.reset_index(drop=True)
    if len(out) == 0 and len(df) > 0 and where:
        # repair: find the predicate that killed the set and relax it
        for c in where:
            mask, how = _fuzzy_mask(df, c)
            if mask is not None:
                keep = [w for w in where if w is not c]
                r = df
                for w in keep:
                    r = r[OPS[w["op"]](r[w["col"]], w["val"])]
                r = r[mask.loc[r.index]].reset_index(drop=True)
                if len(r) > 0:
                    if ctx is not None:
                        ctx.repairs.append((c["col"], c["val"], how, len(r)))
                    return r
    return out


def _exec_node(n, results, ctx):
    op = n["op"]
    p = n.get("params", {})
    src = results[n["inputs"][0]] if n.get("inputs") else None

    if op == "sql":
        return pd.read_sql_query(p["sql"], ctx.conn)
    if op == "scan":
        return ctx.table(p["table"])
    if op == "filter":
        return _apply_where(src, p.get("where", []), ctx, results)
    if op == "project":
        cols = []
        for c in p["columns"]:
            if c in src.columns:
                cols.append(c)
            elif any(x == c + "_x" or x.startswith(c + "_r") for x in src.columns):
                cols.append(next(x for x in src.columns
                                 if x == c + "_x" or x.startswith(c + "_r")))
            elif src.shape[1] == 1:
                cols.append(src.columns[0])
            else:
                raise KeyError("project: column %r not found; have %s"
                               % (c, list(src.columns)[:12]))
        return src[cols].copy()
    if op == "distinct":
        return src[list(p["columns"])].drop_duplicates().reset_index(drop=True)
    if op == "join":
        if p.get("right_ref"):
            right = results[p["right_ref"]]
        else:
            right = ctx.table(p["right"])
        pairs = [x for x in p["on"] if isinstance(x, (list, tuple)) and len(x) == 2]
        if not pairs:
            raise ValueError("join: 'on' must be a list of [left, right] pairs")
        left_on = [a for a, _ in pairs]
        right_on = [b for _, b in pairs]
        src = src.copy()
        right = right.copy()
        for l, r in zip(left_on, right_on):
            if str(src[l].dtype) != str(right[r].dtype):
                if src[l].dtype == object or right[r].dtype == object:
                    # BIRD keys are often TEXT with leading zeros on one side only
                    src[l] = src[l].astype(str).str.strip()
                    right[r] = right[r].astype(str).str.strip()
                else:
                    # e.g. a nullable int column read as float64 vs int64
                    src[l] = pd.to_numeric(src[l], errors="coerce")
                    right[r] = pd.to_numeric(right[r], errors="coerce")
        ctx.n_joins += 1
        # Left column names must never be renamed: later nodes reference them.
        # Each join gets a fresh suffix so self-joins cannot collide.
        return src.merge(right, left_on=left_on, right_on=right_on,
                         how=p.get("how", "inner"),
                         suffixes=("", "_r%d" % ctx.n_joins))
    if op == "group_count":
        name = p.get("name", "count")
        return (src.groupby(list(p["by"]), dropna=False).size()
                .reset_index(name=name))
    if op == "count":
        return pd.DataFrame({"count": [int(len(src))]})
    if op == "sort":
        by = [s["col"] for s in p["by"]]
        asc = [not s.get("desc", False) for s in p["by"]]
        return src.sort_values(by=by, ascending=asc).reset_index(drop=True)
    if op == "limit":
        return src.head(int(p["k"])).reset_index(drop=True)
    if op == "sem_filter":
        return semops.sem_filter(src, p["predicate"], p["columns"], ctx.llm)
    if op == "sem_topk":
        return semops.sem_topk(src, p["criterion"], p["columns"], int(p["k"]), ctx.llm)
    if op == "sem_map":
        return semops.sem_map(src, p["instruction"], p["columns"], p["out"], ctx.llm)
    if op == "sem_agg":
        return semops.sem_agg(src, p["instruction"], p["columns"], ctx.llm,
                              method=p.get("method", "single"),
                              out=p.get("out", "answer"))
    if op == "output":
        col = p.get("col")
        mode = p.get("as", "scalar")
        if col is not None and not isinstance(src, pd.DataFrame):
            return src
        if col is not None and isinstance(src, pd.DataFrame) and col not in src.columns:
            col = None
        if isinstance(src, pd.DataFrame) and not src.empty:
            if mode == "list":
                return src[col].tolist() if col else src.iloc[:, -1].tolist()
            if mode == "text":
                return src[col].iloc[0] if col else src.iloc[0, -1]
            return src[col].iloc[0] if col else src.iloc[0, 0]
        return None
    raise ValueError("unimplemented op %r" % op)


def run(plan, ctx, trace=None):
    results = {}
    for n in plan["nodes"]:
        results[n["id"]] = _exec_node(n, results, ctx)
        if trace is not None:
            v = results[n["id"]]
            nrow = len(v) if hasattr(v, "__len__") and hasattr(v, "columns") else 1
            trace.append((n["id"], n["op"], nrow))
    return results[plan["nodes"][-1]["id"]]
