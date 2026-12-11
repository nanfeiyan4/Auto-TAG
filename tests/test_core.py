import sqlite3
import sys

import pandas as pd
import pytest

sys.path.insert(0, "/root/tagc")

from exec import semops
from exec.engine import Ctx, run
from ir.ops import Plan
from ir.typeck import check
from llm.client import MockClient, lexicon_sentiment

CATALOG = {
    "reviews": ["review_id", "book_id", "text"],
    "books": ["book_id", "title", "genre", "price"],
}


@pytest.fixture
def llm():
    return MockClient()


def test_operator_semantics(llm):
    df = pd.DataFrame({
        "review_id": [1, 2, 3, 4],
        "text": ["This is a great book, I love it.",
                 "Terrible and boring, I hate it.",
                 "Oh great, just what I needed.",
                 "It has 300 pages."],
    })
    out = semops.sem_filter(df, "the review is positive", ["text"], llm)
    expect = [t for t in df["text"] if lexicon_sentiment(t) == "positive"]
    assert out["text"].tolist() == expect


def test_plan_and_exec(llm):
    p = Plan()
    a = p.add("scan", table="reviews")
    b = p.add("sem_filter", [a], predicate="the review is positive", columns=["text"])
    c = p.add("group_count", [b], by=["book_id"], name="n")
    d = p.add("filter", [c], where=[{"col": "book_id", "op": "==", "val": 10}])
    p.add("output", [d], col="n", **{"as": "scalar"})

    conn = sqlite3.connect(":memory:")
    pd.DataFrame({
        "review_id": [1, 2, 3, 4, 5],
        "book_id": [10, 10, 10, 11, 11],
        "text": ["great book, love it", "boring and dull", "wonderful writing",
                 "awful, hate it", "excellent, best ever"],
    }).to_sql("reviews", conn, index=False)
    ctx = Ctx(conn, CATALOG, llm)
    val = int(run(p.to_dict(), ctx))
    assert val == 2  # book 10 has two positive reviews

    errors, info = check(p.to_dict(), CATALOG)
    assert errors == []
    assert info["semantic_ops"] == 1


def test_typeck_catches_bad_column():
    p = Plan()
    a = p.add("scan", table="reviews")
    p.add("filter", [a], where=[{"col": "no_such_col", "op": "==", "val": 1}])
    errors, _ = check(p.to_dict(), CATALOG)
    assert any("no_such_col" in e for e in errors)


def test_typeck_catches_unknown_table():
    p = Plan()
    p.add("scan", table="nope")
    errors, _ = check(p.to_dict(), CATALOG)
    assert any("nope" in e for e in errors)
