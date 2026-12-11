import sqlite3
import sys

import pytest

sys.path.insert(0, "/root/tagc")

from compile import planner, templates
from eval.harness import RunCtx, catalog_of, evaluate, operator_accuracy
from eval.synth_ds import build
from llm.client import CachedClient, MockClient


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    db = str(d / "tag.db")
    build(db, n_reviews=400)
    conn = sqlite3.connect(db)
    llm = MockClient()
    return db, str(d / "queries.json"), conn, llm


def test_operator_accuracy_high(env):
    db, _, conn, llm = env
    m = operator_accuracy(conn, llm)
    assert m["precision"] > 0.85 and m["recall"] > 0.85


def test_pipeline_em(env):
    db, qpath, conn, llm = env
    ctx = RunCtx(conn, catalog_of(conn), llm)
    rows, agg = evaluate(db, qpath, llm, ctx, templates.build, verbose=False)
    by_id = {r["id"]: r for r in rows}
    assert by_id["q3"]["ok"] is True, by_id["q3"]
    assert by_id["q5"]["ok"] is True, by_id["q5"]
    assert agg["em"] >= 0.6


def test_planner_rejects_garbage(env):
    _, _, conn, llm = env
    cat = catalog_of(conn)
    plan, report = planner.plan_with_llm("How many positive reviews?", cat, llm)
    assert plan is None
    assert report["attempts"] >= 1


def test_parse_plan_accepts_fenced_json(env):
    _, _, conn, llm = env
    raw = '```json\n{"nodes":[{"id":"n1","op":"scan","inputs":[],"params":{"table":"books"}}]}\n```'
    plan, err = planner.parse_plan(raw)
    assert err is None and plan["nodes"][0]["op"] == "scan"


def test_sql_udf_matches_pandas(env):
    """Two implementations of the same semantics must agree exactly."""
    import pandas as pd

    from exec import semops
    from exec.sqludf import SemRegistry
    from llm.client import lexicon_sentiment

    db, _, conn, llm = env
    reg = SemRegistry()
    n_vals = reg.prefetch_filter(conn, "reviews", "text", "is_positive",
                                 "the review is positive", llm)
    reg.install(conn)
    sql_count = conn.execute(
        "select count(*) from reviews where sem_filter('is_positive', text) = 1"
    ).fetchone()[0]

    df = pd.read_sql_query("select review_id, text from reviews", conn)
    pandas_count = len(semops.sem_filter(df, "the review is positive", ["text"], llm))

    assert sql_count == pandas_count
    assert n_vals > 0
    # and both must agree with the construction-time label
    gt = conn.execute(
        "select count(*) from gt_reviews where label='positive'").fetchone()[0]
    assert abs(sql_count - gt) <= 0.05 * len(df)
