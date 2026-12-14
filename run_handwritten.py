"""Run TAG-Bench's hand-written LOTUS pipelines on the *same* model we use.

Why a shim instead of installing LOTUS: the released pipelines only call
sem_filter / sem_topk / sem_agg / sem_map, so re-implementing those four against
our own operator layer removes the runtime as a confound. Both arms (expert plan
vs synthesized plan) then share model, prompts-side operators, cache, budget and
scoring, and differ only in who wrote the plan.

All LM calls are forced to TAG_MODEL, including the hardcoded gpt-4o knowledge
lookups inside hand_written.py - otherwise the baseline would silently use a
different model for exactly the world-knowledge queries we care about.
"""
from __future__ import annotations

import importlib
import json
import os
import re
import sys
import time
import types

sys.path.insert(0, "/root/tagc")
os.chdir("/root/tagbench/tag")
sys.path.insert(0, "/root/tagbench/tag")

from llm import env as envmod

envmod.load_env()

import openai
import pandas as pd

from llm.client import BudgetClient, BudgetExceeded, CachedClient, OpenAIClient

MODEL = os.environ.get("TAG_MODEL", "deepseek-chat")
BUDGET = int(os.environ.get("TAG_BUDGET", "3000"))

# --- force every OpenAI call to the same model -------------------------------
_orig_create = openai.resources.chat.completions.Completions.create


def _create(self, *args, **kwargs):
    kwargs["model"] = MODEL
    return _orig_create(self, *args, **kwargs)


openai.resources.chat.completions.Completions.create = _create

# --- stub lotus so hand_written.py imports without the package --------------
lotus = types.ModuleType("lotus")
lm_mod = types.ModuleType("lotus.models")
st_mod = types.ModuleType("lotus.settings")


class _LM:
    def __init__(self, *a, **k):
        pass


lm_mod.LM = _LM
st_mod.configure = lambda **k: None
lotus.models, lotus.settings = lm_mod, st_mod
lotus.logger = types.SimpleNamespace(setLevel=lambda *a: None)
sys.modules["lotus"] = lotus
sys.modules["lotus.models"] = lm_mod
sys.modules["lotus.settings"] = st_mod

budget = BudgetClient(OpenAIClient(), BUDGET)
llm = CachedClient(budget)

PH = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _cols(template, df):
    return [c for c in dict.fromkeys(PH.findall(template)) if c in df.columns]


def _fill(template, row):
    return PH.sub(lambda m: str(row.get(m.group(1), "")) if m.group(1) in row
                  else m.group(0), template)


def _run_prompts(prompts, system=None, max_tokens=64):
    uniq = list(dict.fromkeys(prompts))
    outs = llm.complete_many(uniq, system=system, max_tokens=max_tokens)
    return dict(zip(uniq, outs))


def _sem_filter(self, instruction, default=False, **kw):
    rows = self.to_dict("records")
    if not rows:
        return self
    filled = [_fill(instruction, r) for r in rows]
    prompt_of = {f: f + "\nAnswer with only 'yes' or 'no'." for f in set(filled)}
    got = _run_prompts([prompt_of[f] for f in filled],
                       system="You are a strict classifier. Answer only 'yes' or 'no'.",
                       max_tokens=4)
    keep = [got[prompt_of[f]].strip().lower().startswith("y") for f in filled]
    return self[keep].reset_index(drop=True)


def _sem_topk(self, instruction, k, **kw):
    rows = self.to_dict("records")
    if not rows:
        return self
    filled = [_fill(instruction, r) for r in rows]
    prompt_of = {f: f + "\nRate 0 (least) to 1 (most) and answer with only the number."
                 for f in set(filled)}
    got = _run_prompts([prompt_of[f] for f in filled], max_tokens=8)
    def sc(f):
        try:
            return float(re.findall(r"-?\d+(?:\.\d+)?", got[prompt_of[f]])[-1])
        except Exception:
            return 0.0
    scores = [sc(f) for f in filled]
    out = self.copy()
    out["_score"] = scores
    out = out.sort_values("_score", ascending=False, kind="stable").head(int(k))
    return out.drop(columns=["_score"]).reset_index(drop=True)


def _sem_map(self, instruction, suffix="_map", **kw):
    rows = self.to_dict("records")
    filled = [_fill(instruction, r) for r in rows]
    got = _run_prompts(filled, max_tokens=128)
    out = self.copy()
    out[suffix] = [got[f] for f in filled]
    return out


def _sem_agg(self, instruction, all_cols=False, suffix="_output", **kw):
    rows = self.to_dict("records")
    if not rows:
        return pd.DataFrame({suffix: [""]})
    cols = list(self.columns) if all_cols else _cols(instruction, self)
    units = [json.dumps({c: str(r.get(c, "")) for c in cols}, ensure_ascii=False)
             for r in rows]
    blocks, cur, size = [], [], 0
    for u in units:
        if size + len(u) + 1 > 48000 and cur:
            blocks.append("\n".join(cur)); cur, size = [], 0
        cur.append(u); size += len(u) + 1
    if cur:
        blocks.append("\n".join(cur))
    blocks = blocks[:24]
    level = 0
    while len(blocks) > 1 and level < 3:
        parts = [llm.complete(f"{instruction}\nData:\n{b}") for b in blocks]
        blocks, cur, size = [], [], 0
        for u in parts:
            if size + len(u) + 1 > 48000 and cur:
                blocks.append("\n".join(cur)); cur, size = [], 0
            cur.append(u); size += len(u) + 1
        if cur:
            blocks.append("\n".join(cur))
        level += 1
    ans = llm.complete(f"{instruction}\nData:\n{blocks[0]}")
    return pd.DataFrame({suffix: [ans]})


pd.DataFrame.sem_filter = _sem_filter
pd.DataFrame.sem_topk = _sem_topk
pd.DataFrame.sem_map = _sem_map
pd.DataFrame.sem_agg = _sem_agg

mod = importlib.import_module("hand_written")


def pred_str(pred):
    if isinstance(pred, list):
        return ", ".join(str(x) for x in pred)
    return str(pred)


def main():
    from eval import tagbench as tb
    qs = tb.load_queries()
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="")
    a = ap.parse_args()
    if a.ids:
        want = {x.strip() for x in a.ids.split(",")}
        qs = [q for q in qs if q["id"] in want]
    ids = [q["id"] for q in qs]
    qtype = {q["id"]: q["type"] for q in qs}
    gold = {q["id"]: q["answer"] for q in qs}
    rows, out = [], {}
    for qid in ids:
        fn = getattr(mod, "pipeline_%s" % qid, None)
        if fn is None:
            print("no pipeline", qid); continue
        budget.reset()
        lm0 = llm.stats()["lm_calls"]
        tic = time.time()
        try:
            pred, _ = fn()
            err = None
        except BudgetExceeded:
            pred, err = None, "budget_exceeded"
        except Exception as e:
            pred, err = None, "%s: %s" % (type(e).__name__, str(e)[:120])
        p = pred_str(pred)
        cmp = tb.compare(qtype[qid], p, gold[qid])
        rows.append({"id": qid, "type": qtype[qid], "pred": p, "gt": gold[qid],
                     "cmp": cmp, "valid": err is None, "err": err, "lm": llm.stats()["lm_calls"] - lm0,
                     "latency": round(time.time() - tic, 1)})
        out[qid] = rows[-1]
        mark = "OK " if cmp["ok"] else "MISS"
        print("%s %-4s %-12s %6.1fs pred=%.50r gt=%.30r %s" % (
            mark, qid, qtype[qid], time.time() - tic, p, gold[qid],
            ("ERR " + err) if err else ""), flush=True)
        json.dump(out, open("/root/tagc/out_handwritten.json", "w"),
                  indent=1, ensure_ascii=False)
    json.dump(out, open("/root/tagc/out_handwritten.json", "w"), indent=1, ensure_ascii=False)
    print("\n=== summary ===")
    for k, v in tb.summarize(rows).items():
        print("  %-12s %s" % (k, json.dumps(v)))


if __name__ == "__main__":
    main()
