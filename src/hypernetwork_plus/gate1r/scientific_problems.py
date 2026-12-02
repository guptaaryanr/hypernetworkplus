"""Calibration-only electrical/thermal conservation problems with exact references."""
from fractions import Fraction as F
import hashlib
import json
import random
import re

VERSION = "r1-science-v1"
MEDIA = ("electrical", "thermal")
REGIMES = ("equilibrium", "transient")
LEVELS = (1, 2)
TOL = F(1, 2000)  # half of one unit in the third decimal place
NUMBER = r"[+-]?(?:[0-9]+/[0-9]+|(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,2})?)"


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def reference(p):
    """Exact Cramer's rule at equilibrium; simultaneous forward Euler in time."""
    n = p["n"]
    g, b, s = [p[k] for k in ("g", "boundary", "source")]
    h = p["coupling"]
    if p["regime"] == "equilibrium":
        r = [g[i] * b[i] + s[i] for i in range(n)]
        if n == 1:
            return [F(r[0], g[0])]
        a, d = g[0] + h, g[1] + h
        det = a * d - h * h
        if det <= 0:
            raise ValueError("Nonunique equilibrium")
        return [F(d*r[0]+h*r[1], det), F(h*r[0]+a*r[1], det)]
    x = list(map(F, p["initial"]))
    for _ in range(p["steps"]):
        old = x
        x = [old[i] + F(p["dt"], p["capacity"][i]) * (
            s[i] + g[i]*(b[i]-old[i]) + (h*(old[1-i]-old[i]) if n==2 else 0)
        ) for i in range(n)]
    return x


def independent_check(p, result):
    """Check equilibrium balance directly; check transient with affine matrix powers."""
    n, h = p["n"], p["coupling"]
    g, b, s = [p[k] for k in ("g", "boundary", "source")]
    if len(result) != n or any(k <= 0 for k in g) or (n == 2 and h <= 0):
        return False
    if p["regime"] == "equilibrium":
        return all(s[i] + g[i]*(b[i]-result[i]) + (
            h*(result[1-i]-result[i]) if n==2 else 0) == 0 for i in range(n))
    dt, c = p["dt"], p["capacity"]
    if any(dt*(g[i]+h) >= c[i] for i in range(n)):
        return False
    # Augment the state by 1, then evaluate a matrix power.
    m = [[F(0) for _ in range(n+1)] for _ in range(n+1)]
    for i in range(n):
        m[i][i] = 1 - F(dt*(g[i]+h), c[i])
        if n == 2:
            m[i][1-i] = F(dt*h, c[i])
        m[i][n] = F(dt*(g[i]*b[i]+s[i]), c[i])
    m[n][n] = F(1)
    def multiply(a, b):
        return [[sum(a[i][k]*b[k][j] for k in range(n+1)) for j in range(n+1)] for i in range(n+1)]
    power = [[F(i==j) for j in range(n+1)] for i in range(n+1)]
    for _ in range(p["steps"]):
        power = multiply(power, m)
    x0 = [F(v) for v in p["initial"]] + [F(1)]
    return all(sum(power[i][j]*x0[j] for j in range(n+1)) == result[i] for i in range(n))


def generate(seed=410002, per_stratum=8):
    if per_stratum < 1:
        raise ValueError("positive per_stratum required")
    rng = random.Random(seed)
    rows, seen = [], set()
    for medium in MEDIA:
        for regime in REGIMES:
            for n in LEVELS:
                for _ in range(per_stratum):
                    for attempt in range(10000):
                        # A positive boundary conductance at every node guarantees uniqueness.
                        off = 20 if medium == "thermal" else 0
                        p = dict(medium=medium, regime=regime, n=n,
                                 boundary=[off+rng.randint(2, 12) for i in range(n)],
                                 g=[rng.randint(1, 4) for i in range(n)],
                                 source=[rng.randint(1, 6) for i in range(n)],
                                 coupling=rng.randint(1, 3) if n==2 else 0,
                                 target=rng.randrange(n))
                        if regime == "transient":
                            p.update(initial=[off+rng.randint(0, 1) for i in range(n)],
                                     capacity=[rng.choice((8, 10, 12, 16)) for i in range(n)],
                                     steps=2, dt=1)
                        key = sha([VERSION, p])
                        if key not in seen:
                            break
                    else:
                        raise RuntimeError("exhausted unique problem generation")
                    seen.add(key)
                    values = reference(p)
                    if not independent_check(p, values):
                        raise AssertionError("Reference audit failed")
                    rows.append(dict(id=key, kind="science", domain=medium, family=f"{medium}/{regime}/n{n}",
                                     split="gate1r_calibration", generator_version=VERSION, seed=seed,
                                     payload=p, answer=str(values[p["target"]]), reference_values=list(map(str, values))))
    rng.shuffle(rows)
    return rows


def render(row):
    p = row["payload"]
    n, h = p["n"], p["coupling"]
    electrical = p["medium"] == "electrical"
    state, su, gu, iu, cu = ("voltage", "V", "S", "A", "F") if electrical else (
        "temperature", "deg C", "W/K", "W", "J/K")
    flow = "current" if electrical else "heat flow"
    system = "electrical circuit" if electrical else "thermal network"
    lines = [f"Consider a lumped {system} with {n} unknown internal node(s).",
             f"A conductance G carries {flow} into a node at rate G times (the other node's {state} minus this node's {state}).",
             f"Positive source terms inject {'current' if electrical else 'heat'} into the internal nodes."]
    for i in range(n):
        lines.append(f"Node {i+1} connects to a fixed boundary at {p['boundary'][i]} {su} by conductance {p['g'][i]} {gu}; its source injects {p['source'][i]} {iu}.")
    if n==2:
        lines.append(f"Nodes 1 and 2 are also connected by a conductance of {h} {gu}.")
    if p["regime"] == "equilibrium":
        lines.append("At steady state the net incoming flow at each internal node, including its source, is zero.")
        lines.append(f"Determine the steady-state {state} of node {p['target']+1}, in {su}.")
    else:
        for i in range(n):
            lines.append(f"Node {i+1} starts at {p['initial'][i]} {su} and has {'capacitance' if electrical else 'heat capacity'} {p['capacity'][i]} {cu}.")
        lines.append(f"Use exactly {p['steps']} simultaneous forward Euler steps of {p['dt']} s. At each step, add dt times the net incoming flow divided by the node capacity to its old state. Evaluate all flows using the old states.")
        lines.append(f"Determine the {state} of node {p['target']+1} after {p['steps']} steps, in {su}.")
    lines.append("You may show brief working. End with exactly one line FINAL: <number> (replace <number> with your answer, without units). Give an exact integer/fraction or round to at least three decimal places.")
    return "\n".join(lines)


def parse_numeric(text):
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    marks = [x for x in lines if re.match(r"FINAL\s*:", x, re.I)]
    if len(marks)!=1 or marks[0]!=lines[-1]:
        return None, "missing_or_ambiguous_final"
    match = re.fullmatch(r"FINAL\s*:\s*("+NUMBER+r")", marks[0], re.I)
    if not match or len(match[1])>64:
        return None, "invalid_final"
    try:
        return F(match[1]), "valid"
    except (ValueError, ZeroDivisionError):
        return None, "invalid_final"


def correct(pred, answer):
    return pred is not None and abs(pred-F(answer)) <= TOL
