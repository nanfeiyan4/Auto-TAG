"""Build a synthetic TAG corpus whose ground truth is known by construction.

Design note: labels are assigned at build time, so we can measure
(i) operator accuracy against ground truth and (ii) plan-level EM separately.
A small fraction of rows is deliberately "hard" (lexicon disagrees with label)
so the mock LLM is imperfect, like a real model.
"""
from __future__ import annotations

import json
import os
import random
import sqlite3

POS = ["great", "excellent", "wonderful", "brilliant", "elegant"]
NEG = ["boring", "dull", "tedious", "shallow", "disappointing"]
TECH = ["algorithm", "concurrency", "cache", "compiler", "index", "latency",
        "throughput", "transaction", "replica", "query"]
GENRES = ["systems", "theory", "fiction", "history", "design"]
TITLE_A = ["Deep", "Quiet", "Long", "Hidden", "Broken", "Small", "Fast", "Wide"]
TITLE_B = ["Systems", "Algorithms", "Index", "Cache", "Replica", "Latency",
           "Queries", "Machines", "Papers", "Networks"]

TEMPLATES = {
    "positive": ["This book is {adj}. I love it.", "A wonderful read, {adj} throughout.",
                 "Absolutely {adj}, a masterpiece."],
    "negative": ["It is {adj}. I hate it.", "A tediously {adj} experience.",
                 "Disappointing and {adj}."],
    "neutral": ["It has {n} pages and {m} chapters.", "The book weighs {n} grams.",
                "Published in {n}, reprinted {m} times."],
    "sarcastic": ["Oh great, just what I needed.", "Thanks a lot for this {adj} mess.",
                  "As if this were {adj}."],
}
HARD_NEG = ["I love how boring this is.", "Great, another dull chapter.",
            "Wonderful: {n} pages of nothing."]


def _text(kind, rng, tech_n=0):
    tpl = rng.choice(TEMPLATES[kind])
    adj = rng.choice(NEG if kind == "negative" else POS)
    s = tpl.format(adj=adj, n=rng.randint(120, 900), m=rng.randint(1, 20))
    if tech_n:
        words = ", ".join(rng.sample(TECH, min(tech_n, len(TECH))))
        s += " The book covers %s in depth." % words
    return s


def build(db_path, seed=7, n_books=120, n_reviews=900, hard_frac=0.05):
    rng = random.Random(seed)
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    if os.path.exists(db_path):
        os.remove(db_path)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("CREATE TABLE books (book_id INTEGER, title TEXT, genre TEXT, "
                "price REAL, revenue INTEGER, year INTEGER)")
    cur.execute("CREATE TABLE reviews (review_id INTEGER, book_id INTEGER, text TEXT)")
    cur.execute("CREATE TABLE gt_books (book_id INTEGER, is_classic INTEGER)")
    cur.execute("CREATE TABLE gt_reviews (review_id INTEGER, label TEXT, tech INTEGER)")

    books = []
    for i in range(n_books):
        bid = i + 1
        span = len(TITLE_A) * len(TITLE_B)
        title = "%s %s" % (TITLE_A[i % len(TITLE_A)],
                           TITLE_B[(i // len(TITLE_A)) % len(TITLE_B)])
        if i // span:
            title += " (Vol. %d)" % (i // span + 1)
        genre = GENRES[i % len(GENRES)]
        books.append((bid, title, genre, round(rng.uniform(15, 90), 2),
                      rng.randint(1000, 900000), rng.randint(1980, 2024)))
    cur.executemany("INSERT INTO books VALUES (?,?,?,?,?,?)", books)
    cur.executemany("INSERT INTO gt_books VALUES (?,?)",
                    [(b[0], 1 if b[0] % 7 == 0 else 0) for b in books])

    kinds = ["positive", "negative", "neutral", "sarcastic"]
    weights = [0.40, 0.30, 0.15, 0.15]
    reviews, gt = [], []
    # three reviews get unique high tech counts so top-k is unambiguous
    tech_plan = {11: 5, 22: 4, 33: 3}
    sys_ids = sorted({b[0] for b in books if b[2] == "systems"})
    for r in range(n_reviews):
        rid = r + 1
        bid = sys_ids[rid % len(sys_ids)] if rid in tech_plan else rng.randint(1, n_books)
        kind = rng.choices(kinds, weights=weights)[0]
        tech = tech_plan.get(rid, 0)
        text = _text(kind, rng, tech_n=tech)
        label = kind
        if rng.random() < hard_frac and bid > 5 and kind == "negative":
            text = rng.choice(HARD_NEG).format(n=rng.randint(120, 900))
            label = "negative"
        reviews.append((rid, bid, text))
        gt.append((rid, label, tech))
    cur.executemany("INSERT INTO reviews VALUES (?,?,?)", reviews)
    cur.executemany("INSERT INTO gt_reviews VALUES (?,?,?)", gt)
    conn.commit()

    # ---- queries ----
    qbook = books[2][1]              # early book: only clean rows
    qbook_id = books[2][0]
    systems_ids = {b[0] for b in books if b[2] == "systems"}

    n_pos = cur.execute(
        "select count(*) from gt_reviews g join reviews r on r.review_id=g.review_id "
        "where r.book_id=? and g.label='positive'", (qbook_id,)).fetchone()[0]
    n_sarc = cur.execute(
        "select count(*) from gt_reviews where label='sarcastic'").fetchone()[0]
    n_classic = cur.execute("select count(*) from gt_books where is_classic=1").fetchone()[0]

    cand = [(rid, tech) for rid, label, tech in gt
            if tech > 0]
    cand_all = []
    for rid, label, tech in gt:
        bid = cur.execute("select book_id from reviews where review_id=?", (rid,)).fetchone()[0]
        if bid in systems_ids:
            cand_all.append((rid, tech))
    cand_all.sort(key=lambda x: (-x[1], x[0]))
    top3 = [rid for rid, _ in cand_all[:3]]

    queries = [
        {"id": "q1", "type": "comparison", "capability": "reasoning",
         "nl": 'How many positive reviews does the book "%s" have?' % qbook,
         "book_id": qbook_id, "book_title": qbook, "gt": n_pos, "metric": "exact"},
        {"id": "q2", "type": "ranking", "capability": "reasoning",
         "nl": "List the ids of the 3 most technical reviews among books in the systems genre.",
         "gt": top3, "metric": "exact"},
        {"id": "q3", "type": "match", "capability": "reasoning",
         "nl": "How many sarcastic reviews are there in total?",
         "gt": n_sarc, "metric": "exact"},
        {"id": "q4", "type": "match", "capability": "knowledge",
         "nl": "How many books are considered classics?",
         "gt": n_classic, "metric": "exact"},
        {"id": "q5", "type": "aggregation", "capability": "reasoning",
         "nl": 'Summarize what readers think of the book "%s".' % qbook,
         "book_id": qbook_id, "book_title": qbook, "gt": None, "metric": "nonempty"},
    ]
    with open(os.path.join(os.path.dirname(db_path), "queries.json"), "w") as f:
        json.dump(queries, f, indent=2)
    conn.close()
    return queries


if __name__ == "__main__":
    qs = build("/root/tagc/data/tag.db")
    for q in qs:
        print(q["id"], q["type"], "->", q["gt"])
