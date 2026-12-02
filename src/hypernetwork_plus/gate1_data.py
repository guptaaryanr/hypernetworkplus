"""CPU-only problem difficulty, canonical signatures, audits and split generation."""
import argparse
from collections import Counter, defaultdict
import json
import operator
from pathlib import Path
import statistics
import hashlib
from .problems import DEVELOPMENT, generate, read_jsonl, digest

OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "min": min, "max": max}
COMM = {"+", "*", "min", "max"}


def independent_values(p):
    nodes = {n["name"]: n for n in p["nodes"]}
    memo = {}
    active = set()
    def visit(v):
        if type(v) is int:
            return v
        if v in memo:
            return memo[v]
        if v in active:
            raise ValueError("Cycle in problem")
        active.add(v)
        n = nodes[v]
        a, b = map(visit, n["args"])
        value = OPS[n["op"]](a, b)
        memo[v] = value if p["modulus"] is None else value % p["modulus"]
        active.remove(v)
        return memo[v]
    answer = visit(p["output"])
    if len(memo) != len(nodes) or len(nodes) != len(p["nodes"]) or answer != p["answer"]:
        raise ValueError(f"Reference/ancestry mismatch: {p['id']}")
    return memo


def features(p):
    values = independent_values(p)
    depths, fanout = {}, Counter()
    counts = Counter()
    operands, special = [], []
    for i, n in enumerate(p["nodes"]):
        args = n["args"]
        refs = [a for a in args if isinstance(a, str)]
        fanout.update(refs)
        counts[n["op"]] += 1
        depth = 1 + max([depths[a] for a in refs], default=0)
        depths[n["name"]] = depth
        v = [values[a] if isinstance(a, str) else a for a in args]
        operands.extend(v)
        if n["op"] in ("*", "min", "max"):
            special.append((i, depth, max(map(abs, v))))
    vals = list(values.values())
    literals = [a for n in p["nodes"] for a in n["args"] if type(a) is int]
    return {
        "node_count": len(vals), "dependency_depth": depths[p["output"]],
        "max_fanout": max(fanout.values(), default=0),
        "reused_nodes": sum(v > 1 for v in fanout.values()),
        "literal_count": len(literals), "max_abs_literal": max(map(abs, literals), default=0),
        "max_abs_operand": max(map(abs, operands), default=0),
        "max_abs_intermediate": max(map(abs, vals), default=0),
        "mean_abs_intermediate": statistics.mean(map(abs, vals)),
        "negative_intermediates": sum(v < 0 for v in vals),
        "zero_intermediates": sum(v == 0 for v in vals),
        "negative_operands": sum(v < 0 for v in operands),
        "negative_answer": int(p["answer"] < 0),
        "answer_digits": len(str(abs(p["answer"]))),
        "max_intermediate_digits": max(len(str(abs(v))) for v in vals),
        "add_count": counts["+"], "subtract_count": counts["-"],
        "multiply_count": counts["*"], "min_count": counts["min"], "max_count": counts["max"],
        "special_op_position": special[0][0] if special else None,
        "special_op_depth": special[0][1] if special else None,
        "special_op_max_abs_operand": special[0][2] if special else None,
    }


def canonical_graph(p, erase_numbers=False):
    """Canonicalise small DAGs under variable renaming, valid topological reorder,
    commutative operand swap. Preserve sharing, operation and literal occurrences.
    Enumerate all valid orders (n<=8), not a general graph-isomorphism library.
    """
    nodes = {n["name"]: n for n in p["nodes"]}
    if len(nodes) > 8:
        raise ValueError("Small-DAG canonicalisation limited to eight nodes")
    best = None
    def walk(order, remaining, mapped, encoded):
        nonlocal best
        if not remaining:
            code = json.dumps([encoded, mapped[p["output"]]], separators=(",", ":"))
            if best is None or code < best:
                best = code
            return
        for name in sorted(remaining):
            node = nodes[name]
            if any(isinstance(a, str) and a not in mapped for a in node["args"]):
                continue
            args = [["ref", mapped[a]] if isinstance(a, str) else
                    ["literal", None if erase_numbers else a] for a in node["args"]]
            if node["op"] in COMM:
                args.sort(key=lambda x: json.dumps(x, separators=(",", ":")))
            walk(order+[name], remaining-{name}, {**mapped, name: len(order)},
                 encoded+[[node["op"], args]])
    walk([], set(nodes), {}, [])
    if best is None:
        raise ValueError("Invalid DAG")
    return digest(best)


def expression_key(p):
    """Conservative integer expression normal form. No constant folding: equal
    answers are not duplicate computational tasks. Handles AC (+, *, min, max)
    and signed additive regrouping, not distributivity or general equivalence.
    Modular min/max do not commute with arbitrary rewrites; use graph key there.
    """
    if p["modulus"] is not None:
        return digest([p["modulus"], canonical_graph(p)])
    nodes = {n["name"]: n for n in p["nodes"]}
    def key(v):
        if type(v) is int:
            return ("num", v)
        node = nodes[v]
        op = node["op"]
        if op in ("+", "-"):
            def terms(w, sign=1):
                if isinstance(w, str) and nodes[w]["op"] in ("+", "-"):
                    a, b = nodes[w]["args"]
                    return terms(a, sign)+terms(b, sign if nodes[w]["op"] == "+" else -sign)
                return [(sign, key(w))]
            return ("sum", tuple(sorted(terms(v), key=repr)))
        def flatten(w):
            if isinstance(w, str) and nodes[w]["op"] == op:
                return [term for a in nodes[w]["args"] for term in flatten(a)]
            return [key(w)]
        return (op, tuple(sorted(flatten(v), key=repr)))
    return digest(key(p["output"]))


def signatures(p):
    return {"graph_key": canonical_graph(p), "template_key": canonical_graph(p, True),
            "expression_key": expression_key(p)}


def enrich(p):
    return {**p, **signatures(p), "difficulty": features(p)}


def audit(rows, prior=()):
    # Recompute signatures independently rather than trusting embedded metadata.
    previous = [enrich(p) for p in prior]
    current = [enrich(p) for p in rows]
    keys = ("id", "graph_key", "expression_key", "template_key")
    prior_keys = {k: {x[k] for x in previous} for k in keys}
    overlap = {k: sum(p[k] in prior_keys[k] for p in current) for k in keys}
    within = {k: len(current)-len({p[k] for p in current}) for k in keys}
    by_family = {}
    for family in sorted({p["family"] for p in current}):
        rs = [p for p in current if p["family"] == family]
        summary = {}
        for k in rs[0]["difficulty"]:
            vs = [p["difficulty"][k] for p in rs if p["difficulty"][k] is not None]
            if vs:
                summary[k] = {"n": len(vs), "min": min(vs), "mean": statistics.mean(vs),
                              "median": statistics.median(vs), "max": max(vs)}
        by_family[family] = {"n": len(rs), "difficulty": summary,
                             "answer_frequencies": dict(Counter(str(p["answer"]) for p in rs))}
    return {"n": len(current), "prior_n": len(previous), "overlap_rows": overlap,
            "within_duplicate_rows": within, "by_family": by_family}


def prepare(seed, stage, per_family, nodes, bound, prior, template_disjoint=False):
    """Balanced sequential rejection of duplicate tasks, not difficulty/accuracy selection."""
    previous = [enrich(p) for p in prior]
    keys = ["id", "graph_key", "expression_key"] + (["template_key"] if template_disjoint else [])
    seen = {k: {p[k] for p in previous} for k in keys}
    wanted = {f"{t}/{r}": per_family for t, r in DEVELOPMENT}
    selected = []
    for offset in range(1000):
        if all(v == 0 for v in wanted.values()):
            break
        batch = generate(seed+offset, nodes, bound, max(wanted.values()),
                         split=stage, arithmetic="integer")
        for p in batch:
            if wanted[p["family"]] == 0:
                continue
            p = enrich(p)
            if any(p[k] in seen[k] for k in keys):
                continue
            for k in keys:
                seen[k].add(p[k])
            p["master_seed"] = seed
            selected.append(p)
            wanted[p["family"]] -= 1
    if any(wanted.values()):
        raise RuntimeError(f"Insufficient distinct examples: {wanted}")
    # Deterministic interleaving independent of answers.
    import random
    random.Random(seed ^ 0xA17).shuffle(selected)
    return selected


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    a = sub.add_parser("audit")
    a.add_argument("--data", type=Path, required=True)
    a.add_argument("--exclude", type=Path, nargs="*", default=[])
    a.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("prepare")
    b.add_argument("--seed", type=int, required=True)
    b.add_argument("--stage", choices=["discovery", "validation", "confirmation", "template_check"], required=True)
    b.add_argument("--per-family", type=int, required=True)
    b.add_argument("--nodes", type=int, choices=[4, 6, 8], default=6)
    b.add_argument("--literal-bound", type=int, default=13)
    b.add_argument("--exclude", type=Path, nargs="+", required=True)
    b.add_argument("--template-disjoint", action="store_true")
    b.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    prior = [p for path in args.exclude for p in read_jsonl(path)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "audit":
        report = audit(read_jsonl(args.data), prior)
        report["dataset_sha256"] = sha256(args.data)
        report["excluded_files"] = {str(p): sha256(p) for p in args.exclude}
        with args.out.open("x") as f:
            json.dump(report, f, indent=2)
    else:
        if args.per_family < 1 or args.literal_bound < 2:
            ap.error("Invalid count or bound")
        manifest = args.out.with_suffix(".audit.json")
        if args.out.exists() or manifest.exists():
            raise FileExistsError("Dataset or manifest already exists")
        rows = prepare(args.seed, args.stage, args.per_family, args.nodes,
                       args.literal_bound, prior, args.template_disjoint)
        report = audit(rows, prior)
        for k in ("id", "graph_key", "expression_key"):
            if report["overlap_rows"][k] or report["within_duplicate_rows"][k]:
                raise RuntimeError(f"Duplicate {k}")
        with args.out.open("x") as f:
            for p in rows:
                f.write(json.dumps(p, sort_keys=True)+"\n")
        report.update(stage=args.stage, master_seed=args.seed,
                      template_disjoint=args.template_disjoint, dataset_sha256=sha256(args.out),
                      excluded_files={str(p): sha256(p) for p in args.exclude})
        with manifest.open("x") as f:
            json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "by_family"}, indent=2))

if __name__ == "__main__":
    main()
