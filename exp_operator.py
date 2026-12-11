"""How reliable are the semantic operators, and does a definition slot help?

This is the measurement the TAG paper never reports: it separates
'plan is wrong' from 'the LM judgement is wrong'.
"""
from __future__ import annotations

import sqlite3
import sys

import pandas as pd

sys.path.insert(0, "/root/tagc")

from exec import semops
from llm import env as envmod
from llm.client import CachedClient, OpenAIClient

DEFS = {
    "positive": ("the review is positive",
                 "Positive means the reviewer expresses overall approval. "
                 "Sarcastic praise ('oh great, another dull chapter') is NEGATIVE. "
                 "Factual statements without evaluation are NOT positive."),
    "sarcastic": ("the review is sarcastic",
                  "Sarcastic means the wording is positive or friendly but the intent is "
                  "mocking or negative (e.g. 'oh great, just what I needed', "
                  "'thanks a lot for this brilliant mess'). Plain negative complaints "
                  "(e.g. 'it is dull, I hate it') are NOT sarcastic."),
    "classic": ("the book is considered a classic",
                "A classic is a widely recognised, enduring work in its field, "
                "not merely an old or popular title."),
}


def prf(pred_ids, gt_pos, n):
    tp = len(pred_ids & gt_pos)
    fp = len(pred_ids - gt_pos)
    fn = len(gt_pos - pred_ids)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return tp, fp, fn, prec, rec, f1


def main():
    envmod.load_env()
    llm = CachedClient(OpenAIClient())
    conn = sqlite3.connect("/root/tagc/data/tag.db")
    reviews = pd.read_sql_query("select review_id, text from reviews", conn)
    rgt = dict(conn.execute("select review_id, label from gt_reviews").fetchall())
    books = pd.read_sql_query("select book_id, title, genre from books", conn)
    bgt = dict(conn.execute("select book_id, is_classic from gt_books").fetchall())

    print("%-9s %-9s %5s %7s %7s %7s  tp/fp/fn" % ("predicate", "variant", "n", "prec", "rec", "f1"))
    for key in ("positive", "sarcastic", "classic"):
        pred, definition = DEFS[key]
        if key == "classic":
            df, idcol, gtd = books, "book_id", bgt
            cols = ["title", "genre"]
            gt_pos = {k for k, v in gtd.items() if v == 1}
        else:
            df, idcol, gtd = reviews, "review_id", rgt
            cols = ["text"]
            gt_pos = {k for k, v in gtd.items() if v == key}
        for variant, d in (("bare", None), ("defined", definition)):
            out = semops.sem_filter(df, pred, cols, llm, definition=d)
            pred_ids = set(out[idcol].tolist())
            tp, fp, fn, p, r, f = prf(pred_ids, gt_pos, len(df))
            print("%-9s %-9s %5d %7.3f %7.3f %7.3f  %d/%d/%d"
                  % (key, variant, len(df), p, r, f, tp, fp, fn))
    print("\ncache:", llm.stats())
    return 0


if __name__ == "__main__":
    sys.exit(main())
