"""Logical IR: operator specs."""
from __future__ import annotations

import itertools

SEMANTIC_OPS = {"sem_filter", "sem_map", "sem_topk", "sem_agg", "sem_join"}

SPECS = {
    "scan":        {"required": ["table"]},
    "sql":         {"required": ["sql"]},
    "filter":      {"required": ["where"], "inputs": 1},
    "project":     {"required": ["columns"], "inputs": 1},
    "join":        {"required": ["on"], "inputs": 1},   # right table OR right_ref node
    "distinct":    {"required": ["columns"], "inputs": 1},
    "group_count": {"required": ["by"], "inputs": 1},
    "count":       {"required": [], "inputs": 1},
    "sort":        {"required": ["by"], "inputs": 1},
    "limit":       {"required": ["k"], "inputs": 1},
    "sem_filter":  {"required": ["predicate", "columns"], "inputs": 1},
    "sem_map":     {"required": ["instruction", "columns", "out"], "inputs": 1},
    "sem_topk":    {"required": ["criterion", "columns", "k"], "inputs": 1},
    "sem_agg":     {"required": ["instruction", "columns"], "inputs": 1},
    "output":      {"required": [], "inputs": 1},
}


class Plan:
    def __init__(self):
        self.nodes = []
        self._ids = itertools.count(1)

    def add(self, op, inputs=(), **params):
        if op not in SPECS:
            raise ValueError("unknown op: %s" % op)
        nid = "n%d" % next(self._ids)
        self.nodes.append({"id": nid, "op": op, "inputs": list(inputs), "params": params})
        return nid

    def to_dict(self):
        return {"nodes": self.nodes}

    @staticmethod
    def from_dict(d):
        p = Plan()
        p.nodes = d["nodes"]
        return p

    def semantic_ops(self):
        return [n for n in self.nodes if n["op"] in SEMANTIC_OPS]
