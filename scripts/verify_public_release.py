#!/usr/bin/env python3
"""Verify the released inventory and four primary paired matrices (stdlib only).

No network, model loading, output writing or Git mutations. Run before producing
local audit outputs. A successful result does not certify privacy, licensing or
end-to-end reproducibility.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path, PurePosixPath

# n, m, null, best fixed, hindsight family, hindsight instance oracle
SPECS = (
    ('A-discovery', 'data/gate1/discovery.jsonl', 'results/gate1/smol17_discovery', (192, 25, 107, 123, 132, 171)),
    ('A-validation', 'data/gate1/validation.jsonl', 'results/gate1/smol17_validation', (192, 25, 90, 108, 117, 157)),
    ('B-development', 'data/gate1/bank_b/development.jsonl', 'results/gate1/bank_b/development', (192, 11, 92, 139, 140, 175)),
    ('C-discovery', 'data/gate1r/bankc_v1/discovery_n6.jsonl', 'results/gate1r/bankc_v1/discovery/megascience15/n6/run1', (72, 49, 49, 55, 61, 67)),
)
MANIFEST = 'docs/release/manifest.json'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def safe_path(root, rel):
    p = PurePosixPath(rel)
    require(not p.is_absolute() and bool(p.parts) and '..' not in p.parts and '.git' not in p.parts
            and p.as_posix() == rel and '\\' not in rel, f'unsafe path: {rel}')
    dst = root.joinpath(*p.parts)
    require(dst.resolve().is_relative_to(root.resolve()), f'escaping path: {rel}')
    require(not any(q.is_symlink() for q in [dst, *dst.parents] if q != root and q.is_relative_to(root)), f'symlink: {rel}')
    return dst


def read_sums(root, filename):
    entries = {}
    for line in (root / filename).read_text(encoding='utf-8').splitlines():
        m = re.fullmatch(r'([0-9a-f]{64})  (.+)', line)
        require(m is not None, f'invalid checksum line in {filename}')
        digest, rel = m.groups()
        require(rel not in entries, f'duplicate checksum path: {rel}')
        p = safe_path(root, rel)
        require(p.is_file() and sha(p) == digest, f'checksum mismatch or absent file: {rel}')
        entries[rel] = digest
    return entries


def read_matrix(path):
    with path.open(newline='', encoding='utf-8') as f:
        header, *rows = csv.reader(f)
    require(header[:3] == ['id', 'family', 'null'] and len(header) == len(set(header)), f'bad header: {path.name}')
    require(all(len(r) == len(header) for r in rows), f'ragged matrix: {path.name}')
    return header, rows


def matrix_counts(root, spec):
    name, data, base, expected = spec
    base, data = root / base, root / data
    c, r = base / 'correctness_matrix.csv', base / 'response_matrix.csv'
    ch, cr = read_matrix(c)
    rh, rr = read_matrix(r)
    d = [json.loads(s) for s in data.read_text(encoding='utf-8').splitlines() if s.strip()]
    require(ch == rh and len(cr) == len(rr) == len(d), f'{name}: shape mismatch')
    n, m = len(cr), len(ch) - 2
    totals, families, ids, oracle = [0] * m, {}, set(), 0
    for x, u, response in zip(d, cr, rr):
        require(u[:2] == response[:2] == [x['id'], x['family']], f'{name}: identity/family mismatch')
        require(x['id'] not in ids, f'{name}: duplicate ID')
        ids.add(x['id'])
        require(all(v in ('0', '1') for v in u[2:]), f'{name}: nonbinary correctness')
        y = list(map(int, u[2:]))
        require(response[2:] == [str(v-y[0]) for v in y], f'{name}: response subtraction mismatch')
        f = families.setdefault(x['family'], [0] * m)
        for j, v in enumerate(y):
            totals[j] += v
            f[j] += v
        oracle += int(any(y))
    comp = json.loads((base / 'complete.json').read_text(encoding='utf-8'))
    require(comp.get('complete') is True, f'{name}: incomplete historical run')
    for p, k in ((c, 'matrix_sha256'), (r, 'response_matrix_sha256')):
        historic = comp.get('files', {}).get(p.name, comp.get(k))
        require(historic == sha(p), f'{name}: original completion hash mismatch: {p.name}')
    got = (n, m, totals[0], max(totals), sum(max(v) for v in families.values()), oracle)
    require(got == expected, f'{name}: expected {expected}, got {got}')
    return got, ids


def verify_staged(root, expected):
    """Check that the fresh Git index contains exactly the reviewed bytes."""
    require((root / ".git").is_dir(), "--staged requires a fresh Git checkout")
    rows = subprocess.check_output(["git", "-C", str(root), "ls-files", "--stage", "-z"]).split(b"\0")
    index = {}
    for row in rows:
        if not row:
            continue
        meta, name = row.split(b"\t", 1)
        mode, oid, stage = meta.decode("ascii").split()
        rel = name.decode("utf-8")
        require(stage == "0" and rel not in index and mode in ("100644", "100755"), f"invalid index entry: {rel}")
        index[rel] = oid
    require(set(index) == expected, "staged file set differs from release inventory")
    for rel, oid in index.items():
        b = safe_path(root, rel).read_bytes()
        got = hashlib.sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest()
        require(got == oid, f"staged blob differs from reviewed release bytes: {rel}")
    print(f"PASS Git index matches all {len(expected)} reviewed files")


def verify(root, staged=False):
    root = root.resolve()
    require(not root.is_symlink(), 'root must be a real directory')
    sums = read_sums(root, 'SHA256SUMS')
    manifest = json.loads((root / MANIFEST).read_text(encoding='utf-8'))
    require(manifest['public_version'] == 'v1.0.0', 'unexpected manifest version')
    mapped = {item['path']: item['public_sha256'] for item in manifest['included']}
    require(len(mapped) == len(manifest['included']), 'duplicate manifest path')
    require(mapped == {k: v for k, v in sums.items() if k != MANIFEST}, 'manifest/inventory mismatch')
    expected = set(sums) | {'SHA256SUMS'}
    actual = set()
    for p in root.rglob('*'):
        rel = p.relative_to(root)
        if rel.parts[0] == '.git':
            continue
        # Locally generated Python bytecode is not release evidence.
        if '__pycache__' in rel.parts and p.suffix == '.pyc' and not p.is_symlink():
            continue
        require(not p.is_symlink(), f'unexpected symlink: {rel}')
        if p.is_file():
            actual.add(rel.as_posix())
    require(actual == expected, 'inventory mismatch: extra=' + ', '.join(sorted(actual-expected)) + '; missing=' + ', '.join(sorted(expected-actual)))
    closure = root / 'docs/closure'
    closure_sums = read_sums(closure, 'SHA256SUMS')
    require(set(closure_sums) == {'README.md', 'closure_style.tex', 'scientific_closure_report.tex', 'scientific_closure_report.pdf', 'executive_summary.tex', 'executive_summary.pdf'}, 'closure checksum set mismatch')
    print(f'PASS released inventory and checksums: {len(expected)} files')
    ids, cells = set(), 0
    for spec in SPECS:
        got, subset = matrix_counts(root, spec)
        require(not (ids & subset), 'problem-ID overlap across primary matrices')
        ids |= subset
        n,m,null,fixed,family,oracle = got
        cells += n*m
        print(f'PASS {spec[0]}: {n} x {m}; null={null}, fixed={fixed}, family={family}, oracle={oracle}')
    require((len(ids), cells) == (648, 15240), 'corpus total mismatch')
    print('PASS 648 distinct IDs, 15,240 fixed cells; original matrix completion hashes agree')
    if staged:
        verify_staged(root, expected)
    print('Scope: released bytes and numerical counts only; not a privacy or GPU-reproduction certification.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument('--staged', action='store_true', help='also check SHA-1 Git index bytes against the reviewed release')
    a = ap.parse_args()
    try:
        verify(a.root, staged=a.staged)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as e:
        ap.exit(1, f'FAIL: {e}\n')

if __name__ == '__main__':
    main()
