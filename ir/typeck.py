"""?????????? + ??? + ???????"""
from __future__ import annotations

from ir.ops import SEMANTIC_OPS, SPECS


def _check_where(nid, where, cols, errors, where_name="where"):
    for c in where:
        if c.get("col") not in cols:
            errors.append("%s: %s ????? %r" % (nid, where_name, c.get("col")))
        if "op" not in c:
            errors.append("%s: %s ?? op" % (nid, where_name))


def check(plan, catalog):
    """catalog: {table: [col, ...]}??? (errors, info)?"""
    errors = []
    cols = {}
    seen = []
    for n in plan["nodes"]:
        nid, op = n["id"], n["op"]
        p = n.get("params", {})
        ins = n.get("inputs", [])
        spec = SPECS.get(op)
        if spec is None:
            errors.append("%s: ???? %r" % (nid, op))
            cols[nid] = set()
            continue
        for r in spec["required"]:
            if r not in p:
                errors.append("%s: ???? %r" % (nid, r))
        for i in ins:
            if i not in seen:
                errors.append("%s: ?? %r ????????" % (nid, i))
        if len(ins) < spec.get("inputs", 0):
            errors.append("%s: ?? %d ?????? %d" % (nid, spec.get("inputs", 0), len(ins)))

        base = list(cols.get(ins[0], set())) if ins else []
        if op == "scan":
            t = p.get("table")
            if t not in catalog:
                errors.append("%s: ??? %r" % (nid, t))
            cols[nid] = set(catalog.get(t, []))
        elif op == "filter":
            _check_where(nid, p.get("where", []), base, errors)
            for w in p.get("where", []):
                if isinstance(w, dict) and "ref" in w and w["ref"] not in seen:
                    errors.append("%s: ref %r not defined before" % (nid, w["ref"]))
            cols[nid] = set(base)
        elif op == "project":
            for c in p.get("columns", []):
                if c not in base:
                    errors.append("%s: project ????? %r" % (nid, c))
            cols[nid] = set(p.get("columns", []))
        elif op == "distinct":
            for c in p.get("columns", []):
                if c not in base:
                    errors.append("%s: distinct col %r not found" % (nid, c))
            cols[nid] = set(p.get("columns", []))
        elif op == "join":
            if p.get("right_ref"):
                rr = p["right_ref"]
                if rr not in seen:
                    errors.append("%s: right_ref %r not defined before" % (nid, rr))
                rcols = set(cols.get(rr, set()))
            else:
                right = p.get("right")
                if right not in catalog:
                    errors.append("%s: unknown table %r" % (nid, right))
                rcols = set(catalog.get(right, []))
            for pair in p.get("on", []):
                if len(pair) != 2:
                    errors.append("%s: on needs a [left, right] pair" % nid)
                    continue
                if pair[0] not in base:
                    errors.append("%s: on left col %r missing" % (nid, pair[0]))
                if pair[1] not in rcols:
                    errors.append("%s: on right col %r missing" % (nid, pair[1]))
            cols[nid] = set(base) | rcols
        elif op == "group_count":
            for c in p.get("by", []):
                if c not in base:
                    errors.append("%s: group_count ? %r ???" % (nid, c))
            cols[nid] = set(p.get("by", [])) | {p.get("name", "count")}
        elif op == "sort":
            for s in p.get("by", []):
                if s.get("col") not in base:
                    errors.append("%s: sort ? %r ???" % (nid, s.get("col")))
            cols[nid] = set(base)
        elif op == "count":
            cols[nid] = {"count"}
        elif op in ("limit", "output"):
            cols[nid] = set(base)
        elif op == "sem_filter":
            for c in p.get("columns", []):
                if c not in base:
                    errors.append("%s: sem_filter ? %r ???" % (nid, c))
            cols[nid] = set(base)
        elif op == "sem_map":
            for c in p.get("columns", []):
                if c not in base:
                    errors.append("%s: sem_map ? %r ???" % (nid, c))
            cols[nid] = set(base) | {p.get("out", "_out")}
        elif op == "sem_topk":
            for c in p.get("columns", []):
                if c not in base:
                    errors.append("%s: sem_topk ? %r ???" % (nid, c))
            cols[nid] = set(base)
        elif op == "sem_agg":
            cols[nid] = {"answer"}
        else:
            cols[nid] = set(base)

        seen.append(nid)

    info = {
        "semantic_ops": sum(1 for n in plan["nodes"] if n["op"] in SEMANTIC_OPS),
        "nodes": len(plan["nodes"]),
    }
    return errors, info


def check_loose(plan, catalog):
    """Structural check only: used when a plan contains a raw `sql` node, whose
    output columns cannot be known statically."""
    errors = []
    seen = []
    for n in plan["nodes"]:
        nid, op = n["id"], n["op"]
        p = n.get("params", {})
        ins = n.get("inputs", [])
        spec = SPECS.get(op)
        if spec is None:
            errors.append("%s: unknown op %r" % (nid, op))
            seen.append(nid)
            continue
        for r in spec["required"]:
            if r not in p:
                errors.append("%s: missing param %r" % (nid, r))
        for i in ins:
            if i not in seen:
                errors.append("%s: input %r not defined before" % (nid, i))
        if len(ins) < spec.get("inputs", 0):
            errors.append("%s: needs %d inputs, got %d" % (nid, spec.get("inputs", 0), len(ins)))
        seen.append(nid)
    info = {"semantic_ops": sum(1 for n in plan["nodes"] if n["op"] in SEMANTIC_OPS),
            "nodes": len(plan["nodes"])}
    return errors, info
