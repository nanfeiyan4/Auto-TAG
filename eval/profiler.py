"""Column-level schema profile.

Value grounding is a major source of wrong plans: the model knows a column exists
but not its domain ('Magnet' is 'Y'/'N' or 1/0?). We therefore ship, for every
low-cardinality column, up to N distinct values. This is the automated version of
the "expert knowledge of the schema" that hand-written TAG pipelines rely on.
"""
from __future__ import annotations

import pandas as pd

MAX_VALUES = 14
SAMPLE_ROWS = 3000


def profile_table(conn, table):
    cols = [d[1] for d in conn.execute('PRAGMA table_info("%s")' % table).fetchall()]
    try:
        df = pd.read_sql_query('select * from "%s" limit %d' % (table, SAMPLE_ROWS), conn)
    except Exception:
        return "TABLE %s: %s" % (table, ", ".join(cols))
    parts = []
    for c in cols:
        if c not in df.columns:
            parts.append(c)
            continue
        s = df[c]
        nd = int(s.nunique(dropna=True))
        nulls = int(s.isna().sum())
        d = c
        if 0 < nd <= MAX_VALUES:
            vals = [str(v)[:22] for v in s.dropna().unique()[:MAX_VALUES]]
            d += " values{%s}" % ", ".join(vals)
        elif s.dtype == object:
            d += " text"
        else:
            d += " %s" % str(s.dtype)
        if nulls:
            d += " nulls=%d" % nulls
        parts.append(d)
    return "TABLE %s: %s" % (table, "; ".join(parts))


def profile_db(conn):
    tabs = [r[0] for r in conn.execute(
        "select name from sqlite_master where type='table'").fetchall()]
    return "\n".join(profile_table(conn, t) for t in tabs
                     if not t.startswith("sqlite_"))
