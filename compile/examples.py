"""Expert plans distilled from TAG-Bench's hand_written.py, as few-shot examples.

Every example is a faithful translation of the released expert pipeline into the
TAG IR. The retrieval is leave-one-out: a query never sees its own expert plan.
"""
from __future__ import annotations

EXAMPLES = [
    {
        "id": "0", "db": "california_schools", "type": "Match",
        "nl": "Among the schools with the average score in Math over 560 in the SAT "
              "test, how many schools are in counties in the bay area?",
        "plan": {"nodes": [
            {"id": "n1", "op": "scan", "inputs": [], "params": {"table": "satscores"}},
            {"id": "n2", "op": "filter", "inputs": ["n1"],
             "params": {"where": [{"col": "rtype", "op": "==", "val": "S"}]}},
            {"id": "n3", "op": "filter", "inputs": ["n2"],
             "params": {"where": [{"col": "AvgScrMath", "op": ">", "val": 560}]}},
            {"id": "n4", "op": "project", "inputs": ["n3"], "params": {"columns": ["cname"]}},
            {"id": "n5", "op": "distinct", "inputs": ["n4"], "params": {"columns": ["cname"]}},
            {"id": "n6", "op": "sem_filter", "inputs": ["n5"],
             "params": {"predicate": "{cname} is a county in the bay area",
                        "columns": ["cname"]}},
            {"id": "n7", "op": "scan", "inputs": [], "params": {"table": "satscores"}},
            {"id": "n8", "op": "filter", "inputs": ["n7"],
             "params": {"where": [{"col": "rtype", "op": "==", "val": "S"}]}},
            {"id": "n9", "op": "filter", "inputs": ["n8"],
             "params": {"where": [{"col": "AvgScrMath", "op": ">", "val": 560}]}},
            {"id": "n10", "op": "filter", "inputs": ["n9"],
             "params": {"where": [{"col": "cname", "op": "in", "ref": "n6"}]}},
            {"id": "n11", "op": "count", "inputs": ["n10"], "params": {}},
            {"id": "n12", "op": "output", "inputs": ["n11"],
             "params": {"col": "count", "as": "scalar"}}]},
    },
    {
        "id": "50", "db": "california_schools", "type": "Ranking",
        "nl": "Among the magnet schools with SAT test takers of over 500, which "
              "school name sounds most futuristic?",
        "plan": {"nodes": [
            {"id": "n1", "op": "scan", "inputs": [], "params": {"table": "schools"}},
            {"id": "n2", "op": "filter", "inputs": ["n1"],
             "params": {"where": [{"col": "Magnet", "op": "==", "val": 1}]}},
            {"id": "n3", "op": "scan", "inputs": [], "params": {"table": "satscores"}},
            {"id": "n4", "op": "filter", "inputs": ["n3"],
             "params": {"where": [{"col": "rtype", "op": "==", "val": "S"}]}},
            {"id": "n5", "op": "filter", "inputs": ["n4"],
             "params": {"where": [{"col": "NumTstTakr", "op": ">", "val": 500}]}},
            {"id": "n6", "op": "join", "inputs": ["n2"],
             "params": {"right_ref": "n5", "on": [["CDSCode", "cds"]]}},
            {"id": "n7", "op": "sem_topk", "inputs": ["n6"],
             "params": {"criterion": "the school name sounds most futuristic",
                        "columns": ["School"], "k": 1}},
            {"id": "n8", "op": "project", "inputs": ["n7"], "params": {"columns": ["School"]}},
            {"id": "n9", "op": "output", "inputs": ["n8"],
             "params": {"col": "School", "as": "scalar"}}]},
    },
    {
        "id": "81", "db": "california_schools", "type": "Aggregation",
        "nl": "Summarize the qualities of the schools with an average score in Math "
              "under 600 in the SAT test and are exclusively virtual.",
        "plan": {"nodes": [
            {"id": "n1", "op": "scan", "inputs": [], "params": {"table": "satscores"}},
            {"id": "n2", "op": "filter", "inputs": ["n1"],
             "params": {"where": [{"col": "rtype", "op": "==", "val": "S"}]}},
            {"id": "n3", "op": "filter", "inputs": ["n2"],
             "params": {"where": [{"col": "AvgScrMath", "op": "<", "val": 600}]}},
            {"id": "n4", "op": "scan", "inputs": [], "params": {"table": "schools"}},
            {"id": "n5", "op": "filter", "inputs": ["n4"],
             "params": {"where": [{"col": "Virtual", "op": "==", "val": "F"}]}},
            {"id": "n6", "op": "join", "inputs": ["n3"],
             "params": {"right_ref": "n5", "on": [["cds", "CDSCode"]]}},
            {"id": "n7", "op": "sem_agg", "inputs": ["n6"],
             "params": {"instruction": "Summarize the qualities of these schools",
                        "columns": ["School", "City", "County", "District"],
                        "method": "reduce"}},
            {"id": "n8", "op": "output", "inputs": ["n7"],
             "params": {"col": "answer", "as": "text"}}]},
    },
]


def pick(query, k=3):
    """Leave-one-out retrieval: same DB first, same type preferred."""
    cands = [e for e in EXAMPLES if e["db"] == query["db"] and e["id"] != query["id"]]
    same = [e for e in cands if e["type"] == query["type"]]
    other = [e for e in cands if e["type"] != query["type"]]
    chosen = same[:1] + other[:2]
    return [(e["nl"], e["plan"]) for e in chosen[:k]]
