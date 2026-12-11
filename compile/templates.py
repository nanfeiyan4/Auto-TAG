"""Type-conditioned plan templates (slot filling), the P1 baseline for synthesis."""
from __future__ import annotations

from ir.ops import Plan


def plan_count_positive(book_title):
    p = Plan()
    a = p.add("scan", table="reviews")
    b = p.add("join", [a], right="books", on=[["book_id", "book_id"]], how="inner")
    c = p.add("filter", [b], where=[{"col": "title", "op": "==", "val": book_title}])
    d = p.add("sem_filter", [c], predicate="the review is positive", columns=["text"])
    e = p.add("count", [d])
    p.add("output", [e], col="count", **{"as": "scalar"})
    return p


def plan_top_technical_reviews(k=3, genre="systems"):
    p = Plan()
    a = p.add("scan", table="reviews")
    b = p.add("join", [a], right="books", on=[["book_id", "book_id"]], how="inner")
    c = p.add("filter", [b], where=[{"col": "genre", "op": "==", "val": genre}])
    d = p.add("sem_topk", [c], criterion="the review is the most technical",
              columns=["text"], k=k)
    e = p.add("sort", [d], by=[{"col": "review_id", "desc": False}])
    p.add("output", [e], col="review_id", **{"as": "list"})
    return p


def plan_count_sarcastic():
    p = Plan()
    a = p.add("scan", table="reviews")
    b = p.add("sem_filter", [a], predicate="the review is sarcastic", columns=["text"])
    c = p.add("count", [b])
    p.add("output", [c], col="count", **{"as": "scalar"})
    return p


def plan_count_classic():
    p = Plan()
    a = p.add("scan", table="books")
    b = p.add("sem_filter", [a], predicate="the book is a classic",
              columns=["title", "genre"])
    c = p.add("count", [b])
    p.add("output", [c], col="count", **{"as": "scalar"})
    return p


def plan_summarize(book_title):
    p = Plan()
    a = p.add("scan", table="reviews")
    b = p.add("join", [a], right="books", on=[["book_id", "book_id"]], how="inner")
    c = p.add("filter", [b], where=[{"col": "title", "op": "==", "val": book_title}])
    d = p.add("sem_agg", [c], instruction="Summarize what readers think", columns=["text"])
    p.add("output", [d], col="answer", **{"as": "text"})
    return p


def build(query):
    qid = query["id"]
    if qid == "q1":
        return plan_count_positive(query["book_title"])
    if qid == "q2":
        return plan_top_technical_reviews()
    if qid == "q3":
        return plan_count_sarcastic()
    if qid == "q4":
        return plan_count_classic()
    if qid == "q5":
        return plan_summarize(query["book_title"])
    raise KeyError(qid)
