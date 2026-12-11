"""LLM ???????? + ?????? + Mock???????"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Sequence

CACHE_DB = os.environ.get("TAG_CACHE", "/root/tagc/cache/llm.sqlite")
FILTER_SYS = "You are a strict classifier. Answer only 'yes' or 'no'."

POS_WORDS = ("great", "excellent", "love", "best", "wonderful", "beautiful",
             "brilliant", "enjoy", "masterpiece", "elegant")
NEG_WORDS = ("bad", "terrible", "hate", "worst", "boring", "dull", "awful",
             "disappoint", "tedious", "shallow")
SARCASM_HINTS = ("oh great", "just what i needed", "thanks a lot",
                 "couldn't put it down", "as if")
TECH_WORDS = ("algorithm", "concurrency", "cache", "compiler", "index",
              "latency", "throughput", "transaction", "replica", "query")


def filter_prompt(pred: str, row_text: str, definition: str | None = None) -> str:
    head = "Predicate: %s\n" % pred
    if definition:
        head += "Definition: %s\n" % definition
    return head + "Row: %s" % row_text


def score_prompt(criterion: str, row_text: str) -> str:
    return "Criterion: %s\nRow: %s" % (criterion, row_text)


def map_prompt(instruction: str, row_text: str) -> str:
    return "Instruction: %s\nRow: %s" % (instruction, row_text)


def agg_prompt(instruction: str, block: str) -> str:
    return "Instruction: %s\nData:\n%s" % (instruction, block)


class LLMClient:
    model = "base"

    def stats(self):
        return {"lm_calls": 0, "cache_hits": 0, "cache_misses": 0, "hit_rate": 0.0}

    def complete(self, prompt: str, system: str | None = None,
                 temperature: float = 0.0, max_tokens: int = 512) -> str:
        raise NotImplementedError

    def complete_many(self, prompts: Sequence[str], system: str | None = None,
                      temperature: float = 0.0, max_tokens: int = 512,
                      workers: int = 8) -> list[str]:
        if len(prompts) <= 1:
            return [self.complete(p, system, temperature, max_tokens) for p in prompts]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(
                lambda p: self.complete(p, system, temperature, max_tokens), prompts))


class CachedClient(LLMClient):
    """?????????????????????????????"""

    def __init__(self, inner: LLMClient, db_path: str = CACHE_DB):
        self.inner = inner
        self.model = inner.model
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS cache "
            "(key TEXT PRIMARY KEY, model TEXT, prompt TEXT, response TEXT, ts REAL)")
        self._conn.commit()

    def _key(self, prompt, system, temperature):
        raw = json.dumps([self.model, system or "", prompt, round(temperature, 3)],
                         ensure_ascii=False)
        return hashlib.sha256(raw.encode()).hexdigest()

    def complete(self, prompt, system=None, temperature=0.0, max_tokens=512):
        key = self._key(prompt, system, temperature)
        with self._lock:
            row = self._conn.execute(
                "SELECT response FROM cache WHERE key=?", (key,)).fetchone()
        if row is not None:
            self.hits += 1
            return row[0]
        self.misses += 1
        out = self.inner.complete(prompt, system, temperature, max_tokens)
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO cache VALUES (?,?,?,?,strftime('%s','now'))",
                (key, self.model, prompt, out))
            self._conn.commit()
        return out

    def stats(self):
        total = self.hits + self.misses
        return {"lm_calls": total, "cache_hits": self.hits, "cache_misses": self.misses,
                "hit_rate": (self.hits / total) if total else 0.0}


class BudgetExceeded(RuntimeError):
    pass


class BudgetClient(LLMClient):
    """Caps live (non-cached) LM calls, so one pathological query cannot stall a run.

    Sits *inside* the cache: cache hits are free, only real API calls consume
    budget. This is the cost control a TAG system needs anyway - the LLM plans we
    synthesize happily scan 17k distinct names without reducing first.
    """

    def __init__(self, inner: LLMClient, max_live_calls: int):
        self.inner = inner
        self.model = getattr(inner, "model", "?")
        self.max_live_calls = max_live_calls
        self.left = max_live_calls

    def reset(self, n: int | None = None):
        self.left = self.max_live_calls if n is None else n

    def complete(self, prompt, system=None, temperature=0.0, max_tokens=512):
        if self.left <= 0:
            raise BudgetExceeded("per-query LM budget of %d calls exhausted"
                                 % self.max_live_calls)
        self.left -= 1
        return self.inner.complete(prompt, system, temperature, max_tokens)

    def stats(self):
        return self.inner.stats()


class OpenAIClient(LLMClient):
    """OpenAI ?????DeepSeek / ?? / vLLM??"""

    def __init__(self, model=None, base_url=None, api_key=None, timeout=60):
        from openai import OpenAI
        self.model = model or os.environ.get("TAG_MODEL", "deepseek-chat")
        self._cli = OpenAI(
            api_key=api_key or os.environ["OPENAI_API_KEY"],
            base_url=base_url or os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com/v1"),
            timeout=timeout,
        )
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0}

    def complete(self, prompt, system=None, temperature=0.0, max_tokens=512):
        msgs = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt}]
        last = None
        for attempt in range(4):
            try:
                r = self._cli.chat.completions.create(
                    model=self.model, messages=msgs,
                    temperature=temperature, max_tokens=max_tokens)
                if getattr(r, "usage", None):
                    self.usage["prompt_tokens"] += r.usage.prompt_tokens
                    self.usage["completion_tokens"] += r.usage.completion_tokens
                return (r.choices[0].message.content or "").strip()
            except Exception as e:
                last = e
                time.sleep(1.5 * (2 ** attempt))
        raise RuntimeError("LLM call failed after retries: %r" % (last,))


def lexicon_sentiment(text: str) -> str:
    t = text.lower()
    if any(h in t for h in SARCASM_HINTS):
        return "negative"
    pos = sum(t.count(w) for w in POS_WORDS)
    neg = sum(t.count(w) for w in NEG_WORDS)
    if "not " in t:
        pos, neg = neg, pos
    if pos > neg:
        return "positive"
    if neg > pos:
        return "negative"
    return "neutral"


def hash_score(text: str) -> float:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)


def tech_score(text: str) -> float:
    t = text.lower()
    return min(1.0, sum(t.count(w) for w in TECH_WORDS) / 4.0)


def _row_text(rest: str) -> str:
    try:
        obj = json.loads(rest)
        return " | ".join(str(v) for v in obj.values())
    except Exception:
        return rest


class MockClient(LLMClient):
    """?? Mock???=??????=???????=??????????"""
    model = "mock-lexicon-v1"

    def __init__(self):
        self.calls = 0

    def stats(self):
        return {"lm_calls": self.calls, "cache_hits": 0,
                "cache_misses": 0, "hit_rate": 0.0}

    def complete(self, prompt, system=None, temperature=0.0, max_tokens=512):
        self.calls += 1
        if prompt.startswith("Predicate:"):
            head, _, rest = prompt.partition("\nRow: ")
            pred = head[len("Predicate:"):].strip().lower()
            text = _row_text(rest)
            if "positive" in pred:
                return "yes" if lexicon_sentiment(text) == "positive" else "no"
            if "sarcas" in pred:
                return "yes" if any(h in text.lower() for h in SARCASM_HINTS) else "no"
            return "yes" if hash_score(text) > 0.5 else "no"
        if prompt.startswith("Criterion:"):
            head, _, rest = prompt.partition("\nRow: ")
            crit = head[len("Criterion:"):].strip().lower()
            text = _row_text(rest)
            if "technical" in crit:
                return "%.3f" % tech_score(text)
            return "%.3f" % hash_score(text)
        if prompt.startswith("Instruction:"):
            return "SUMMARY: " + prompt.split("Data:", 1)[-1].strip()[:160]
        return "OK"
