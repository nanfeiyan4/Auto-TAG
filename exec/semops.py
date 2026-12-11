"""?????pandas ?? + ???? + ???"""
from __future__ import annotations

import json

import pandas as pd

from llm.client import (FILTER_SYS, agg_prompt, filter_prompt, map_prompt,
                        score_prompt)


def row_text(row: dict, columns) -> str:
    return json.dumps({c: ("%s" % row.get(c, "")) for c in columns}, ensure_ascii=False)


def sem_filter(df: pd.DataFrame, predicate: str, columns, llm, dedup: bool = True,
               name: str = "sem_filter", definition: str | None = None) -> pd.DataFrame:
    if df.empty:
        return df.reset_index(drop=True)
    texts = [row_text(r, columns) for r in df.to_dict("records")]
    if dedup:
        uniq = list(dict.fromkeys(texts))
        outs = llm.complete_many([filter_prompt(predicate, t, definition) for t in uniq],
                                 system=FILTER_SYS, max_tokens=4)
        verdict = {t: o.strip().lower().startswith("y") for t, o in zip(uniq, outs)}
        keep = [verdict[t] for t in texts]
    else:
        outs = llm.complete_many([filter_prompt(predicate, t, definition) for t in texts],
                                 system=FILTER_SYS, max_tokens=4)
        keep = [o.strip().lower().startswith("y") for o in outs]
    return df[keep].reset_index(drop=True)


def sem_topk(df: pd.DataFrame, criterion: str, columns, k: int, llm,
             dedup: bool = True) -> pd.DataFrame:
    if df.empty:
        return df.reset_index(drop=True)
    texts = [row_text(r, columns) for r in df.to_dict("records")]

    def to_score(s: str) -> float:
        try:
            return float(str(s).strip().split()[0])
        except Exception:
            return 0.0

    if dedup:
        uniq = list(dict.fromkeys(texts))
        outs = llm.complete_many([score_prompt(criterion, t) for t in uniq], max_tokens=8)
        smap = {t: to_score(o) for t, o in zip(uniq, outs)}
        scores = [smap[t] for t in texts]
    else:
        outs = llm.complete_many([score_prompt(criterion, t) for t in texts], max_tokens=8)
        scores = [to_score(o) for o in outs]
    out = df.copy()
    out["_score"] = scores
    out = out.sort_values("_score", ascending=False, kind="stable").head(k).reset_index(drop=True)
    return out.drop(columns=["_score"])


def sem_map(df: pd.DataFrame, instruction: str, columns, out_col: str, llm) -> pd.DataFrame:
    if df.empty:
        return df.reset_index(drop=True)
    texts = [row_text(r, columns) for r in df.to_dict("records")]
    uniq = list(dict.fromkeys(texts))
    outs = llm.complete_many([map_prompt(instruction, t) for t in uniq])
    smap = dict(zip(uniq, outs))
    out = df.copy()
    out[out_col] = [smap[t] for t in texts]
    return out


def sem_agg(df: pd.DataFrame, instruction: str, columns, llm,
            method: str = "single", chunk: int = 20, out: str = "answer",
            max_chars: int = 48000, max_rows: int = 400) -> pd.DataFrame:
    """Map-reduce summarisation with a hard prompt budget.

    Without the budget a 100k-row table is packed into one prompt and the API
    rejects it (observed: 1.97M tokens requested). Blocks are summarised
    independently and then reduced hierarchically.
    """
    if df.empty:
        return pd.DataFrame({out: [""]})
    rows = df.to_dict("records")
    truncated = len(rows) > max_rows
    units = [row_text(r, columns) for r in rows[:max_rows]]

    def pack(items):
        blocks, cur, size = [], [], 0
        for u in items:
            if size + len(u) + 1 > max_chars and cur:
                blocks.append("\n".join(cur))
                cur, size = [], 0
            cur.append(u)
            size += len(u) + 1
        if cur:
            blocks.append("\n".join(cur))
        return blocks

    blocks = pack(units)[:24]      # hard cap on reduce fan-out
    level = 0
    while len(blocks) > 1 and level < 3:
        partials = [llm.complete(agg_prompt(instruction + " (partial summary)", b))
                    for b in blocks]
        blocks = pack(partials)
        level += 1
    if len(blocks) == 1:
        ans = llm.complete(agg_prompt(instruction, blocks[0]))
    else:
        ans = llm.complete(agg_prompt(instruction,
                                      "\n".join(b[: max_chars // 4] for b in blocks[:4])))
    return pd.DataFrame({out: [ans]})
