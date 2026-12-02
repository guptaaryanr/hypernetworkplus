"""Strict common final-answer parser."""
import re


def parse(text, modulus):
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    if not lines:
        return None, "missing_final"

    markers = [
        line for line in lines
        if re.match(r"FINAL\s*:", line, re.IGNORECASE)
    ]

    if len(markers) != 1 or markers[0] != lines[-1]:
        return None, "missing_or_ambiguous_final"

    pattern = (
        r"FINAL\s*:\s*([+-]?[0-9]+)"
        if modulus is None
        else r"FINAL\s*:\s*([0-9]+)"
    )

    m = re.fullmatch(
        pattern, lines[-1], re.IGNORECASE
    )

    if not m:
        return None, "invalid_final"

    try:
        answer = int(m.group(1))
    except ValueError:
        return None, "invalid_final"

    if modulus is not None and not 0 <= answer < modulus:
        return None, "out_of_range"

    return answer, "valid"
