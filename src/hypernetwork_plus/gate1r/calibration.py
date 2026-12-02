"""Gate 1R.1/2 null-only paired calibration. Writes exclusively inside Gate 1R paths."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
import subprocess
import time

from . import scientific_problems as science

CFG = Path("configs/gate1r/candidates.json")
LOCK = Path("configs/gate1r/backbones.lock.json")
DATA = Path("data/gate1r/calibration_v1")
RESULTS = Path("results/gate1r/calibration_v1")
ALIASES = ("smol17", "qwen15", "megascience15", "qwenmath15")
TOKENS = 256


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_fingerprint():
    root = Path("src/hypernetwork_plus")
    paths = sorted([*root.joinpath("gate1r").glob("*.py"), *[root/n for n in ("solver.py", "problems.py", "scoring.py")], CFG])
    return hashlib.sha256(json.dumps({str(p):digest(p) for p in paths},sort_keys=True).encode()).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def guard():
    if git("rev-parse", "--show-toplevel") != str(Path.cwd().resolve()):
        raise RuntimeError("Run from the Gate 1R repository root")
    if git("branch", "--show-current") != "gate1r":
        raise RuntimeError("Use the gate1r worktree, not the historical main branch")


def read_rows(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def write_rows(path, rows):
    with path.open("x") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True, allow_nan=False)+"\n")


def lock_models():
    from huggingface_hub import HfApi
    if LOCK.exists():
        raise FileExistsError(LOCK)
    legacy = json.loads(Path("configs/backbones.lock.json").read_text())
    cfg = json.loads(CFG.read_text())
    if set(cfg) != set(ALIASES):
        raise RuntimeError("Unexpected model roster")
    api = HfApi()
    result = {}
    for alias in ALIASES:
        repo = cfg[alias]
        if alias in ("smol17", "qwen15"):
            spec = legacy[alias]
            if spec["repo"] != repo:
                raise RuntimeError("Legacy model mismatch")
            revision = spec["revision"]
        else:
            revision = api.model_info(repo).sha
        if not revision or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise RuntimeError(f"No immutable revision for {repo}")
        result[alias] = dict(repo=repo, revision=revision)
        print(alias, repo, revision)
    write_json(LOCK, result)


def prepare():
    from ..problems import generate
    if DATA.exists():
        raise FileExistsError(DATA)
    exclusions, files = set(), {}
    # Read only previously consumed development directories, never explicit holdouts.
    for root in (Path("data/calibration"), Path("data/gate1")):
        for path in sorted(root.rglob("*.jsonl")):
            if any(any(marker in part.lower() for marker in ("holdout", "sealed", "compositional", "confirmation")) for part in path.parts):
                continue
            rows = read_rows(path)
            if any(isinstance(r, dict) and ("id" in r or "problem_id" in r) for r in rows):
                files[str(path)] = digest(path)
                for r in rows:
                    if isinstance(r, dict):
                        for key in ("id", "problem_id"):
                            if isinstance(r.get(key), str):
                                exclusions.add(r[key])
    if not exclusions:
        raise RuntimeError("No historical instance IDs found")
    arith = generate(410001, 6, 13, 8, "gate1r_calibration", exclusions, arithmetic="integer")
    for r in arith:
        r.update(kind="arithmetic", domain="arithmetic")
    sci = science.generate(410002, 8)
    rows = arith+sci
    random.Random(410003).shuffle(rows)
    ids = {r["id"] for r in rows}
    if len(arith)!=48 or len(sci)!=64 or len(ids)!=112 or ids & exclusions:
        raise AssertionError("Dataset size/independence check failed")
    DATA.mkdir(parents=True, exist_ok=False)
    write_rows(DATA/"problems.jsonl", rows)
    write_json(DATA/"manifest.json", dict(stage="calibration_only", n=len(rows),
               seeds=[410001,410002,410003], counts=dict(Counter(r["family"] for r in rows)),
               prior_ids=len(exclusions), historical_exclusion_files=files,
               reference_checks="science exact balance and independent affine matrix calculation; arithmetic uses legacy generator",
               limitation="Exact-ID exclusion, not a claim of semantic or template independence; no held-out compositions generated",
               dataset_sha256=digest(DATA/"problems.jsonl")))
    print(f"Prepared {len(rows)} cases ({len(arith)} arithmetic + {len(sci)} science).")


def verify_inputs():
    m = json.loads((DATA/"manifest.json").read_text())
    if digest(DATA/"problems.jsonl") != m["dataset_sha256"]:
        raise RuntimeError("Dataset changed")
    for path, expected in m["historical_exclusion_files"].items():
        if digest(path)!=expected:
            raise RuntimeError(f"Historical data changed: {path}")
    if set(json.loads(LOCK.read_text()))!=set(ALIASES):
        raise RuntimeError("Incorrect model lock")
    if git("status", "--porcelain", "--", "src", "configs", str(DATA)):
        raise RuntimeError("Commit source, configuration and calibration data before running")
    return read_rows(DATA/"problems.jsonl")


def prompt_score(row):
    if row["kind"]=="science":
        return science.render(row), science.parse_numeric, lambda pred: science.correct(pred,row["answer"])
    from ..problems import render
    from ..scoring import parse
    return render(row,"equations","work"), lambda text: parse(text,row["modulus"]), lambda pred: pred==row["answer"]


def summarize(rows):
    if not rows:
        raise ValueError("empty result group")
    mean = lambda key: statistics.mean(r[key] for r in rows)
    return dict(n=len(rows), accuracy=mean("correct"), valid_rate=mean("valid"),
                cap_rate=mean("hit_token_cap"), mean_generated_tokens=mean("generated_tokens"),
                median_seconds=statistics.median(r["seconds"] for r in rows), mean_seconds=mean("seconds"),
                peak_reserved_mib=max(r.get("cuda_peak_reserved_mib",0) for r in rows))


def execute(alias, attempt, smoke=False):
    from .solver import ScientificSolver
    rows = verify_inputs()
    if smoke:
        # Same preselected two cases for each model; not eligible as new evidence.
        rows = [next(r for r in rows if r["kind"]==k) for k in ("arithmetic", "science")]
    out = RESULTS/alias/attempt
    out.mkdir(parents=True, exist_ok=False)
    model = ScientificSolver(alias, LOCK)
    meta = dict(**model.metadata(), stage="technical_smoke" if smoke else "baseline_calibration",
                git_revision=git("rev-parse","HEAD"), dataset_sha256=digest(DATA/"problems.jsonl"),
                lock_sha256=digest(LOCK), source_sha256=source_fingerprint(), n_requested=len(rows), token_budget=TOKENS, intervention="null",
                decode="greedy", prompt_protocol="r1-calibration-v1", attempt=attempt)
    write_json(out/"run.json",meta)
    results=[]
    start=time.monotonic()
    with (out/"rows.jsonl").open("x") as f:
        for row in rows:
            prompt, parse, score=prompt_score(row)
            y=model.generate(prompt,TOKENS)
            pred,status=parse(y["text"])
            item=dict(id=row["id"],kind=row["kind"],domain=row["domain"],family=row["family"],
                      answer=str(row["answer"]),prompt=prompt,prediction=None if pred is None else str(pred),
                      parse_status=status,valid=pred is not None,correct=bool(score(pred)),**y)
            results.append(item)
            f.write(json.dumps(item,allow_nan=False)+"\n"); f.flush()
            if len(results)%8==0 or len(results)==len(rows):
                print(f"{alias}: {len(results)}/{len(rows)}",flush=True)
    summary=dict(overall=summarize(results),
                 by_kind={k:summarize([r for r in results if r["kind"]==k]) for k in sorted({r["kind"] for r in results})},
                 by_family={k:summarize([r for r in results if r["family"]==k]) for k in sorted({r["family"] for r in results})},
                 wall_seconds=time.monotonic()-start, rows_sha256=digest(out/"rows.jsonl"))
    write_json(out/"summary.json", summary)
    write_json(out/"complete.json",dict(complete=True,n=len(results),summary_sha256=digest(out/"summary.json")))
    print(json.dumps(summary["by_kind"],indent=2))


def report(attempt, overrides=()):
    selected = {alias: attempt for alias in ALIASES}
    for override in overrides:
        alias, sep, name = override.partition("=")
        if not sep or alias not in selected or not re.fullmatch(r"[A-Za-z0-9_-]{1,40}",name):
            raise ValueError(f"Invalid attempt override: {override}")
        selected[alias] = name
    dataset=read_rows(DATA/"problems.jsonl")
    expected={r["id"] for r in dataset}
    combined={}
    for alias in ALIASES:
        out=RESULTS/alias/selected[alias]
        meta=json.loads((out/"run.json").read_text())
        comp=json.loads((out/"complete.json").read_text())
        summary=json.loads((out/"summary.json").read_text())
        rows=read_rows(out/"rows.jsonl")
        if (meta["stage"]!="baseline_calibration" or meta["dataset_sha256"]!=digest(DATA/"problems.jsonl")
            or meta["lock_sha256"]!=digest(LOCK) or meta["source_sha256"]!=source_fingerprint() or meta["token_budget"]!=TOKENS or not comp["complete"]
            or comp["summary_sha256"]!=digest(out/"summary.json") or summary["rows_sha256"]!=digest(out/"rows.jsonl")
            or {r["id"] for r in rows}!=expected or len(rows)!=len(expected)):
            raise RuntimeError(f"Incomplete or incompatible run: {out}")
        combined[alias]=summary
    report_path=RESULTS/f"comparison_{attempt}.json"
    write_json(report_path,dict(stage="development_only",dataset_sha256=digest(DATA/"problems.jsonl"),source_sha256=source_fingerprint(), attempts=selected, models=combined))
    for alias,s in combined.items():
        a,b=s["by_kind"]["arithmetic"],s["by_kind"]["science"]
        print(f"{alias:16} arithmetic={a['accuracy']:.1%} science={b['accuracy']:.1%} science_valid={b['valid_rate']:.1%} science_cap={b['cap_rate']:.1%} peak={s['overall']['peak_reserved_mib']:.0f}MiB")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="command",required=True)
    sub.add_parser("lock"); sub.add_parser("prepare")
    p=sub.add_parser("run"); p.add_argument("--model",choices=ALIASES,required=True); p.add_argument("--attempt",default="run1"); p.add_argument("--smoke",action="store_true")
    p=sub.add_parser("report"); p.add_argument("--attempt",default="run1"); p.add_argument("--override",action="append",default=[],metavar="ALIAS=ATTEMPT")
    a=ap.parse_args(); guard()
    if hasattr(a,"attempt") and not re.fullmatch(r"[A-Za-z0-9_-]{1,40}",a.attempt):
        ap.error("Invalid attempt name")
    if a.command=="lock": lock_models()
    elif a.command=="prepare": prepare()
    elif a.command=="run": execute(a.model,a.attempt,a.smoke)
    else: report(a.attempt,a.override)


if __name__=="__main__": main()
