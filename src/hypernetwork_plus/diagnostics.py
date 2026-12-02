"""Offline diagnostics only. Strict scoring remains the primary endpoint."""
import re
from collections import defaultdict
from .problems import evaluate
from .scoring import parse

_INTEGER = r"[+-]?[0-9]+"


def _integer(text, modulus):
    if not re.fullmatch(_INTEGER, text):
        return None
    try:
        value = int(text)
    except ValueError:
        return None
    if modulus is not None and not 0 <= value < modulus:
        return None
    return value


def _assignment(line, name, modulus):
    # A declared value, never an evaluated expression or a number mined from prose.
    if not re.match(rf"^{re.escape(name)}\s*=", line):
        return None
    return _integer(line.rsplit("=", 1)[-1].strip(), modulus)


def secondary_parse(text, output, modulus):
    """Fixed conservative recovery for diagnostic purposes, not answer repair.

    Accept a strict final first. For an invalid strict response, accept a unique
    standalone FINAL line with optional Markdown bold or punctuation, a bare
    integer-only response, or a declared output value on the final line if
    there is no FINAL marker anywhere. Reject conflicting/ambiguous markers.
    Never execute generated text or use the true answer to select a candidate.
    """
    primary, _ = parse(text, modulus)
    if primary is not None:
        return primary, "strict"
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    if not lines:
        return None, "unrecovered"
    markers = [x for x in lines if re.search(r"\bFINAL\s*:", x, re.I)]
    if markers:
        if len(markers) != 1 or markers[0] != lines[-1]:
            return None, "ambiguous_final"
        line = markers[0]
        if line.startswith("**") and line.endswith("**"):
            line = line[2:-2].strip()
        m = re.fullmatch(rf"FINAL\s*:\s*({_INTEGER})[.!]?", line, re.I)
        value = _integer(m.group(1), modulus) if m else None
        return (value, "relaxed_final") if value is not None else (None, "unrecovered")
    if len(lines) == 1:
        value = _integer(lines[0], modulus)
        if value is not None:
            return value, "bare_integer"
    value = _assignment(lines[-1], output, modulus)
    return (value, "last_output_assignment") if value is not None else (None, "unrecovered")


def score_diagnostics(problem, text):
    modulus = problem["modulus"]
    strict, status = parse(text, modulus)
    secondary, source = secondary_parse(text, problem["output"], modulus)
    reference = evaluate(problem["nodes"], modulus)
    declarations = defaultdict(set)
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    for line in lines:
        for name in reference:
            v = _assignment(line, name, modulus)
            if v is not None:
                declarations[name].add(v)
    claimed = {n: next(iter(v)) for n, v in declarations.items() if len(v) == 1}
    ambiguous = [n for n in reference if len(declarations.get(n, ())) > 1]
    wrong = [n for n in reference if n in claimed and claimed[n] != reference[n]]
    correct_nodes = sum(claimed.get(n) == v for n, v in reference.items())
    return {
        "prediction": strict, "parse_status": status,
        "valid": strict is not None, "correct": strict == problem["answer"],
        "secondary_prediction": secondary, "secondary_source": source,
        "secondary_valid": secondary is not None,
        "secondary_correct": secondary == problem["answer"],
        "trace_parsed_nodes": len(claimed), "trace_total_nodes": len(reference),
        "trace_correct_nodes": correct_nodes, "trace_ambiguous_nodes": ambiguous,
        "trace_wrong_nodes": wrong, "first_observed_wrong_node": wrong[0] if wrong else None,
        "trace_claims": claimed,
        "trace_output_agrees_with_strict": (claimed[problem["output"]] == strict)
            if problem["output"] in claimed and strict is not None else None,
    }
