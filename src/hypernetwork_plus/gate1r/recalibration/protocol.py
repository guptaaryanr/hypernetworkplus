"""CPU-only prompt and scoring protocol for paired diagnostic recalibration."""
from fractions import Fraction as F
import hashlib
import re
from collections import defaultdict
from .. import scientific_problems as science

CONDITIONS = {'original256': 256, 'original1024': 1024, 'equations1024': 1024}
PER_FAMILY = 2
SEED = 410004


def select_rows(rows):
    by = defaultdict(list)
    for r in rows:
        by[r['family']].append(r)
    if len(rows) != 112 or len({r['id'] for r in rows}) != 112 or len(by) != 14 or any(len(v) != 8 for v in by.values()):
        raise ValueError('Unexpected v1 calibration roster')
    def key(r):
        return hashlib.sha256(f"{SEED}:{r['id']}".encode()).hexdigest()
    selected = [r for family in sorted(by) for r in sorted(by[family], key=key)[:PER_FAMILY]]
    return sorted(selected, key=key)


def conditions(row):
    return tuple(CONDITIONS) if row['kind'] == 'science' else ('original256', 'original1024')


def equations(row):
    """Explicit balances; all coefficients from the question, no solved quantities."""
    p = row['payload']
    n, h = p['n'], p['coupling']
    unit = 'V' if p['medium'] == 'electrical' else 'deg C'
    context = 'electrical circuit voltages' if p['medium'] == 'electrical' else 'thermal network temperatures'
    lines = [f'Find the requested internal node {context}. The fixed boundary values are already included in the following net incoming flow equations. There are exactly {n} internal nodes.']
    for i in range(n):
        x = f'x{i+1}'
        expr = f"{p['source'][i]} + {p['g'][i]}*({p['boundary'][i]} - {x})"
        if n == 2:
            expr += f' + {h}*(x{2-i} - {x})'
        lines.append(f'F{i+1} = {expr}')
    if p['regime'] == 'equilibrium':
        lines.append('Solve ' + ', '.join(f'F{i+1} = 0' for i in range(n)) + ' simultaneously.')
        lines.append(f"Find x{p['target']+1} in {unit}.")
    else:
        lines.append('Initial states: ' + ', '.join(f"x{i+1} = {p['initial'][i]}" for i in range(n)) + '.')
        lines.append(f"Apply exactly {p['steps']} simultaneous forward Euler updates using old values for all F terms:")
        for i in range(n):
            lines.append(f"x{i+1}_new = x{i+1}_old + ({p['dt']}/{p['capacity'][i]})*F{i+1}_old")
        lines.append(f"Find x{p['target']+1} after the updates, in {unit}.")
    # Keep the final-answer request identical to the old science prompts.
    lines.append(science.render(row).splitlines()[-1])
    return '\n'.join(lines)


def prompt(row, condition):
    if condition not in conditions(row):
        raise ValueError('Inapplicable condition')
    if condition == 'equations1024':
        return equations(row)
    if row['kind'] == 'science':
        return science.render(row)
    from ...problems import render
    return render(row, 'equations', 'work')


NUM = re.compile(r'^[+-]?(?:[0-9]+/[0-9]+|(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,2})?)$')
TEX_FRAC = re.compile(r'^([+-]?)\\(?:dfrac|tfrac|frac)\{([+-]?\d+)\}\{([+-]?\d+)\}$')


def numeric(s):
    s = s.strip().replace('−', '-')
    if len(s) > 64:
        return None
    m = TEX_FRAC.fullmatch(s)
    try:
        if m:
            return (-1 if m[1] == '-' else 1) * F(int(m[2]), int(m[3]))
        return F(s) if NUM.fullmatch(s) else None
    except (ValueError, ZeroDivisionError):
        return None


def terminal_lines(text):
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    while lines and lines[-1] in (r'\]', r'\)', '$$', '$'):
        lines.pop()
    return lines


def parse(text, kind):
    """Answer-independent, deliberately conservative terminal numeric extraction.

    Accept one explicit final numeric line or a unique terminal LaTeX box;
    no guessing from intermediate work, no expression evaluation, no oracle use.
    """
    lines = terminal_lines(text)
    if not lines:
        return None, 'missing'
    # Recognize only standalone final labels with a numeric payload.
    finals = []
    for i, line in enumerate(lines):
        m = re.fullmatch(r'(?:\*\*)?FINAL(?: ANSWER)?\s*:\s*(?:\*\*)?\s*(.*)', line, re.I)
        if m:
            val = numeric(m[1].strip().strip('*$').strip())
            if val is not None:
                finals.append((i, val))
    # Match terminal box; allow one integer fraction with nested braces.
    bx = list(re.finditer(r'\\boxed\s*\{', text))
    boxes = []
    for m in bx:
        depth = 1
        for j in range(m.end(), len(text)):
            if text[j] == '{': depth += 1
            elif text[j] == '}': depth -= 1
            if depth == 0:
                val = numeric(text[m.end():j])
                boxes.append((j+1, val))
                break
    candidates = []
    if finals and finals[-1][0] == len(lines)-1:
        if len(finals) != 1:
            return None, 'ambiguous_final'
        candidates.append((finals[-1][1], 'final_line'))
    # A completed terminal box can be on a prose line; only math delimiters
    # and punctuation may follow it. Reject multiple boxes rather than infer intent.
    if len(bx) == 1 and len(boxes) == 1:
        end, val = boxes[0]
        tail = text[end:].replace(r'\]', '').replace(r'\)', '')
        if val is not None and re.fullmatch(r'[\s$*.!]*', tail):
            if any(v != val for _, v in finals):
                return None, 'conflicting_final'
            candidates.append((val, 'terminal_box'))
    if len(lines) == 1 and not candidates:
        val = numeric(lines[0])
        if val is not None:
            candidates.append((val, 'bare_number'))
    if not candidates:
        return None, 'missing_or_ambiguous_final'
    val, status = candidates[0]
    if any(v != val for v, _ in candidates) or any(v is not None and v != val for _, v in boxes):
        return None, 'conflicting_final'
    if kind == 'arithmetic' and val.denominator != 1:
        return None, 'noninteger'
    return val, status


def correct(value, row):
    if value is None:
        return False
    return value == F(row['answer']) if row['kind'] == 'arithmetic' else science.correct(value, row['answer'])


def eos_ids(original, architecture, tokenizer):
    ids = list(original) if isinstance(original, (list, tuple)) else [original]
    if architecture == 'qwen2':
        end = tokenizer.convert_tokens_to_ids('<|im_end|>')
        if end != 151645 or end not in tokenizer.all_special_ids:
            raise RuntimeError('Unexpected Qwen end-of-turn token; inspect tokenizer before proceeding')
        if end not in ids:
            ids.append(end)
    if any(not isinstance(i, int) or i < 0 for i in ids):
        raise ValueError('Invalid EOS configuration')
    return ids
