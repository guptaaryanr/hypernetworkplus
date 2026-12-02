"""Gate 0 procedural DAG benchmark. No model or torch dependencies."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from collections import Counter

TOPOLOGIES = ("chain", "aggregation", "shared")
REGIMES = ("additive", "multiplicative", "conditional")
HOLDOUT = set(zip(TOPOLOGIES, REGIMES))
DEVELOPMENT = tuple(
    (t, r) for t in TOPOLOGIES for r in REGIMES if (t, r) not in HOLDOUT
)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def evaluate(nodes, p):
    values = {}
    for node in nodes:

        def get(v):
            return values[v] if isinstance(v, str) else v

        a, b = map(get, node["args"])
        op = node["op"]
        if op == "+":
            value = a + b
        elif op == "-":
            value = a - b
        elif op == "*":
            value = a * b
        elif op == "min":
            value = min(a, b)
        elif op == "max":
            value = max(a, b)
        else:
            raise ValueError(op)
        values[node["name"]] = value if p is None else value % p
    return values


def build(topology, regime, n, p, rng):
    """All n computed nodes are ancestors of the output. Operands are refs or literals."""
    if n < 4 or p < 2:
        raise ValueError("Require at least 4 computed nodes and modulus >= 2")
    ops = [rng.choice(("+", "-")) for _ in range(n)]
    if regime == "multiplicative":
        ops[rng.randrange(n)] = "*"
    if regime == "conditional":
        ops[rng.randrange(n)] = rng.choice(("min", "max"))
    nodes = []

    def lit():
        return rng.randrange(p)

    def add(a, b):
        i = len(nodes)
        if rng.randrange(2):
            a, b = b, a
        name = f"v{i}"
        nodes.append({"name": name, "op": ops[i], "args": [a, b]})
        return name

    def chain(start, k):
        for _ in range(k):
            start = add(start, lit())
        return start

    def tree(k):
        if k == 0:
            return lit()
        left = rng.randrange(k)
        return add(tree(left), tree(k - 1 - left))

    if topology == "chain":
        out = chain(add(lit(), lit()), n - 1)
    elif topology == "aggregation":
        # Both final branches contain at least one computation, unlike a chain.
        left = rng.randrange(1, n - 1)
        out = add(tree(left), tree(n - 1 - left))
    elif topology == "shared":
        # Diamond with optional extra nodes distributed along four paths.
        extra = [0] * 4
        for _ in range(n - 4):
            extra[rng.randrange(4)] += 1
        root = chain(add(lit(), lit()), extra[0])
        b = chain(add(root, lit()), extra[1])
        c = chain(add(root, lit()), extra[2])
        out = chain(add(b, c), extra[3])
    else:
        raise ValueError(topology)
    assert len(nodes) == n and out == nodes[-1]["name"]
    return nodes, out


def expression(nodes, out, erase_numbers=False):
    """Recursive expression fingerprint, normalising commutative operands.
    Not a complete algebraic equivalence checker; may collapse DAG/tree equivalents.
    """
    by_name = {n["name"]: n for n in nodes}

    def visit(v):
        if isinstance(v, int):
            return ["number", None if erase_numbers else v]
        node = by_name[v]
        args = [visit(a) for a in node["args"]]
        if node["op"] in ("+", "*", "min", "max"):
            args.sort(key=lambda x: json.dumps(x, sort_keys=True))
        return [node["op"], *args]

    return visit(out)


def render(problem, style="equations", response="work"):
    """Only this text is passed to the solver, never the metadata/reference answer."""
    p = problem["modulus"]
    if p is None:
        if style == "guided":
            raise ValueError("Guided modular instructions require a modulus")

        lines = [
            "Compute the following assignments in order "
            "using ordinary integer arithmetic. "
            "Use the exact value of each variable in "
            "subsequent assignments. "
            "For min or max, take the smaller or larger "
            "of the two operands, respectively."
        ]
    else:
        lines = [
            f"Compute the following assignments. "
            f"After EACH operation, reduce its result modulo {p} "
            f"to an integer from 0 to {p-1} before using it again. "
            "For min or max, compare the already-reduced operands."
        ]
    if style == "guided":
        lines.extend(
            [
                f"Every intermediate result must be between 0 and {p-1}.",
                f"If a result is negative, add {p} repeatedly until "
                "it is nonnegative.",
                f"If a result is {p} or greater, subtract {p} repeatedly "
                f"until it is smaller than {p}.",
                f"For example, {p+2} becomes 2, and -3 becomes {p-3}.",
                "Never carry an unreduced result into the next assignment.",
                "For min and max, compare the reduced operands.",
            ]
        )
    for node in problem["nodes"]:
        a, b = node["args"]
        op = node["op"]
        if style in ("equations", "guided"):
            rhs = f"{op}({a}, {b})" if op in ("min", "max") else f"{a} {op} {b}"
            lines.append(f'{node["name"]} = {rhs}')
        elif style == "words":
            phrase = {
                "+": f"add {a} and {b}",
                "-": f"subtract {b} from {a}",
                "*": f"multiply {a} and {b}",
                "min": f"take the smaller of {a} and {b}",
                "max": f"take the larger of {a} and {b}",
            }[op]
            lines.append(f'{node["name"]}: {phrase}.')
        else:
            raise ValueError(style)
    lines.append(f'Find {problem["output"]}.')
    if response == "work":
        lines.append(
            "You may show brief working. End with exactly one line FINAL: <integer> (replace <integer> with your answer)."
        )
    elif response == "compact":
        lines.extend(
            [
                "Calculate each assignment in order.",
                "Write one line per variable, containing only "
                "its name, an equals sign, and its computed integer value.",
                "Do not repeat the original expressions or explain your reasoning.",
                "After all assignments, write exactly one final line "
                "beginning with FINAL: followed by the requested integer.",
            ]
        )
    elif response == "direct":
        lines.append(
            "Return only one line FINAL: <integer> (replace <integer> with your answer)."
        )
    else:
        raise ValueError(response)
    return "\n".join(lines)


def generate(
    seed, n, p, per_family, split="calibration", exclude=(), arithmetic="modular"
):
    if arithmetic not in ("modular", "integer"):
        raise ValueError(arithmetic)

    modulus = p if arithmetic == "modular" else None
    rng = random.Random(seed)
    seen = set(exclude)
    records = []
    for topology, regime in DEVELOPMENT:
        count = attempts = 0
        while count < per_family:
            attempts += 1
            if attempts > per_family * 200:
                raise RuntimeError("Unable to generate enough distinct expressions")
            nodes, out = build(topology, regime, n, p, rng)
            fingerprint = digest(
                [p if arithmetic == "modular" else "integer", expression(nodes, out)]
            )
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            # Exact ordered DAG + operation signature; template holdout is not implemented yet.
            template = [
                [v["op"], [a if isinstance(a, str) else "N" for a in v["args"]]]
                for v in nodes
            ]
            answer = evaluate(nodes, modulus)[out]
            records.append(
                {
                    "id": fingerprint,
                    "split": split,
                    "generator_version": (
                        "g0-1" if arithmetic == "modular" else "g0-3"
                    ),
                    "seed": seed,
                    "family": f"{topology}/{regime}",
                    "topology": topology,
                    "regime": regime,
                    "node_count": n,
                    "modulus": modulus,
                    "arithmetic": arithmetic,
                    "literal_bound": p,
                    "nodes": nodes,
                    "output": out,
                    "template_id": digest(template),
                    "answer": answer,
                }
            )
            count += 1
    rng.shuffle(records)
    return records


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--nodes", type=int, choices=[4, 6, 8], required=True)
    ap.add_argument("--modulus", type=int, choices=[7, 13, 17], default=13)
    ap.add_argument("--arithmetic", choices=["modular", "integer"], default="modular")
    ap.add_argument("--literal-bound", type=int, default=13)
    ap.add_argument("--per-family", type=int, default=32)
    ap.add_argument(
        "--split", choices=["calibration", "calibration_check"], default="calibration"
    )
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.per_family < 1:
        ap.error("per-family must be positive")
    excluded = {r["id"] for file in a.exclude for r in read_jsonl(file)}
    bound = a.modulus if a.arithmetic == "modular" else a.literal_bound
    if bound < 2:
        ap.error("Literal bound must be at least 2")
    records = generate(
        a.seed, a.nodes, bound, a.per_family, a.split, excluded, arithmetic=a.arithmetic
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"Wrote {len(records)} problems to {a.out}")
    for family in sorted({r["family"] for r in records}):
        rs = [r for r in records if r["family"] == family]
        print(
            family,
            "n=",
            len(rs),
            "answer frequencies=",
            dict(sorted(Counter(r["answer"] for r in rs).items())),
        )
    print("Example prompt (reference not included):\n" + render(records[0]))


if __name__ == "__main__":
    main()
