"""P0: semantic operators as SQLite UDFs -- the paper's Figure 1 form.

The paper's Figure 1 puts sem_filter inside SQL, but the released experiments
only used LOTUS dataframe operators. This module implements the SQL form and a
two-pass execution trick:

  pass 1 (prefetch): collect DISTINCT values of the target column, batch-call LM
  pass 2 (SQL):      register cached verdicts as a UDF, run ordinary SQL

Without the prefetch pass, every row triggers a synchronous LM call from inside
the sqlite3 callback (seconds per row, no batching). The prefetch pass is also
the "dedup before calling the LM" optimization that hand-written pipelines do
by hand.
"""
from __future__ import annotations

import json

from llm.client import FILTER_SYS, filter_prompt


class SemRegistry:
    """Holds prefetched verdicts; installs them as SQLite functions."""

    def __init__(self):
        self.defs = {}
        self.calls = 0

    def prefetch_filter(self, conn, table, column, name, predicate, llm):
        sql = 'select distinct "%s" from "%s"' % (column, table)
        vals = [r[0] for r in conn.execute(sql).fetchall() if r[0] is not None]
        prompts = [filter_prompt(predicate, json.dumps({column: str(v)}, ensure_ascii=False))
                   for v in vals]
        outs = llm.complete_many(prompts, system=FILTER_SYS, max_tokens=4)
        self.defs[name] = {v: o.strip().lower().startswith("y") for v, o in zip(vals, outs)}
        self.calls += len(vals)
        return len(vals)

    def install(self, conn):
        reg = self

        def sem_filter(name, value):
            table = reg.defs.get(name)
            if table is None:
                raise ValueError("unknown semantic definition: %r" % (name,))
            return 1 if table.get(value, False) else 0

        conn.create_function("sem_filter", 2, sem_filter, deterministic=True)
        conn.create_function("sem_has_def", 1, lambda n: 1 if n in reg.defs else 0,
                             deterministic=True)
        return conn


def run_sql(conn, sql):
    return conn.execute(sql).fetchall()
