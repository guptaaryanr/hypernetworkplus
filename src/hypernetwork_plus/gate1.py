"""Gate 1 discovery runner. Fixed primary protocol, transactional results.
Do not launch discovery until preflight and the dataset audit are reviewed.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import csv
import json
from pathlib import Path
import time
from .bank import intervention_bank, apply_intervention, layer_map, valid_hook_counts
from .diagnostics import score_diagnostics
from .gate1_data import audit, signatures, features
from .gate1_protocol import (PRIMARY, TOKENS, STYLE, RESPONSE, HOURS, ORDER_SEED, protocol,
                             sha_file, git_head, assert_committed)
from .gate1_store import Ledger, schedule, matrix, hash_object
from .problems import DEVELOPMENT, read_jsonl, render


def export_complete(ledger, problems, bank, out):
    ledger.require_complete()
    rows = ledger.rows()
    values = matrix(rows, problems, bank)
    # Derived exports can be regenerated safely from the immutable complete ledger.
    files = {"rows.jsonl": "".join(json.dumps(row, sort_keys=True)+"\n" for row in rows)}
    for key, contents in files.items():
        path = out/key
        tmp = path.with_suffix(path.suffix+".tmp")
        tmp.write_text(contents)
        tmp.replace(path)
    tmp = out/"correctness_matrix.csv.tmp"
    with tmp.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "family", *[a["id"] for a in bank]])
        for p, row in zip(problems, values):
            w.writerow([p["id"], p["family"], *row])
    tmp.replace(out/"correctness_matrix.csv")
    tmp = out/"response_matrix.csv.tmp"
    with tmp.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "family", *[a["id"] for a in bank]])
        for p, row in zip(problems, values):
            w.writerow([p["id"], p["family"], *[v-row[0] for v in row]])
    tmp.replace(out/"response_matrix.csv")
    report = {"complete": True, "n_problems": len(problems), "n_interventions": len(bank),
              "n_results": len(rows), "completed_episode_hours": ledger.spent()/3600,
              "recorded_active_hours_at_export": ledger.active_spent()/3600,
              "rows_sha256": sha_file(out/"rows.jsonl"), "matrix_sha256": sha_file(out/"correctness_matrix.csv"),
              "response_matrix_sha256": sha_file(out/"response_matrix.csv")}
    tmp = out/"complete.json.tmp"
    tmp.write_text(json.dumps(report, indent=2))
    tmp.replace(out/"complete.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--preflight", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-new-calls", type=int, default=None, help="Stop cleanly after N new committed cells")
    args = ap.parse_args()
    if args.max_new_calls is not None and args.max_new_calls < 1:
        ap.error("--max-new-calls must be positive")
    assert_committed()
    problems = read_jsonl(args.data)
    manifest_path = args.data.with_suffix(".audit.json")
    manifest = json.loads(manifest_path.read_text())
    if manifest["dataset_sha256"] != sha_file(args.data) or manifest["stage"] != "discovery":
        raise RuntimeError("Expected matching discovery audit manifest")
    if manifest["master_seed"] != 310001 or manifest["template_disjoint"]:
        raise RuntimeError("Unexpected discovery seed or sampling policy")
    prior_paths = [Path(p) for p in manifest["excluded_files"]]
    expected_paths = set(Path("data/calibration").glob("*.jsonl"))
    if not expected_paths or not expected_paths.issubset(set(prior_paths)):
        raise RuntimeError("Every calibration dataset must be excluded")
    for path in prior_paths:
        if sha_file(path) != manifest["excluded_files"][str(path)]:
            raise RuntimeError("Exclusion dataset changed")
    prior = [p for path in prior_paths for p in read_jsonl(path)]
    verified = audit(problems, prior)
    for k in ("id", "graph_key", "expression_key"):
        if verified["overlap_rows"][k] or verified["within_duplicate_rows"][k]:
            raise RuntimeError(f"Duplicate {k}")
    if Counter(p["family"] for p in problems) != Counter({f"{t}/{r}":32 for t,r in DEVELOPMENT}):
        raise RuntimeError("Unexpected family counts")
    for p in problems:
        if p["split"] != "discovery" or p["modulus"] is not None or p["node_count"] != 6 or p["literal_bound"] != 13:
            raise RuntimeError("Discovery dataset violates the locked problem distribution")
        if p["difficulty"] != features(p) or any(p[k] != v for k,v in signatures(p).items()):
            raise RuntimeError("Problem metadata mismatch")
    preflight = json.loads(args.preflight.read_text())
    if not preflight["pass"] or not preflight["projection_below_budget"] or not preflight["state_unchanged"]:
        raise RuntimeError("Technical preflight not passed; review before launching")
    if len(preflight["checks"]) != 24 or not all(c["pass"] for c in preflight["checks"]):
        raise RuntimeError("Incomplete preflight")
    # Acquire exclusive process lock before loading a GPU model or opening ledger.
    args.out.mkdir(parents=True, exist_ok=args.resume)
    if (args.out/"QUARANTINE").exists():
        raise RuntimeError("Quarantined run; do not resume")
    with (args.out/"runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        session_start = time.perf_counter()
        started_utc = datetime.now(timezone.utc).isoformat()
        from .solver import Solver
        from .integrity import state_digest
        s = Solver(PRIMARY["alias"], PRIMARY["device"], PRIMARY["dtype"], PRIMARY["threads"])
        cfg = protocol(s)
        if hash_object(cfg) != preflight["protocol_sha256"] or cfg != preflight["protocol"]:
            raise RuntimeError("Preflight no longer matches the execution protocol")
        state_before = state_digest(s.model)
        if state_before != preflight["state_before"]:
            raise RuntimeError("Loaded state differs from the audited model state")
        bank = intervention_bank()
        plan = schedule(problems, bank, ORDER_SEED)
        config = {"protocol": cfg, "data_sha256": sha_file(args.data), "manifest_sha256": sha_file(manifest_path),
                  "preflight_sha256": sha_file(args.preflight), "plan_sha256": hash_object(plan),
                  "n_problems": len(problems), "n_cells": len(plan), "state_sha256": state_before}
        ledger = Ledger(args.out/"ledger.sqlite3", config, plan, resume=args.resume)
        session = None
        status = "interrupted_or_failed"
        prior_active = ledger.active_spent()
        try:
            warm = s.generate("Return only the integer 1.", TOKENS)
            session = ledger.add_session(started_utc,
                                        {"git_revision": git_head(), "model_load_seconds": s.load_seconds,
                                         "warmup_seconds": warm["seconds"]}, time.perf_counter()-session_start)
            (args.out/"run.json").write_text(json.dumps({"config": config, "config_sha256": hash_object(config)}, indent=2))
            if prior_active + time.perf_counter()-session_start >= HOURS*3600 and len(ledger.completed) < len(plan):
                status = "budget_exhausted"
                print("Recorded active budget exhausted; review before any continuation")
                return
            by_id = {p["id"]:p for p in problems}
            actions = {a["id"]:a for a in bank}
            n_new = 0
            for ordinal in ledger.pending():
                if prior_active + time.perf_counter()-session_start >= HOURS*3600 or (args.max_new_calls is not None and n_new >= args.max_new_calls):
                    break
                pid, aid = plan[ordinal]
                p, a = by_id[pid], actions[aid]
                prompt = render(p, STYLE, RESPONSE)
                layers = [] if aid == "null" else layer_map(len(s.layers))[a["region"]]
                begin = time.perf_counter()
                with apply_intervention(s, a, audit=False) as observed:
                    result = s.generate(prompt, TOKENS)
                if not valid_hook_counts(observed, layers):
                    raise RuntimeError("Intervention hook count invalid")
                diagnostics = score_diagnostics(p, result["text"])
                row = {"ordinal": ordinal, "session": session, "id": pid, "family": p["family"],
                       "template_id": p["template_id"], "template_key": p["template_key"],
                       "intervention_id": aid, "intervention": a, "targeted_layers": layers,
                       "observed_hook_calls": observed["calls"], "observed_calls_by_layer": observed["calls_by_layer"],
                       "audit_enabled": False,
                       "prompt": prompt, "answer": p["answer"], "difficulty": p["difficulty"],
                       **result, **diagnostics}
                elapsed = time.perf_counter()-begin
                row["episode_seconds"] = elapsed
                ledger.record(ordinal, row, elapsed, session, time.perf_counter()-session_start)
                n_new += 1
                if len(ledger.completed) % 25 == 0 or len(ledger.completed) == len(plan):
                    # Progress without inspecting performance during the screen.
                    print(f"{len(ledger.completed)}/{len(plan)} cells; {ledger.spent()/3600:.2f} episode hours", flush=True)
            after = state_digest(s.model)
            if after != state_before:
                (args.out/"QUARANTINE").write_text("Persistent model state changed; do not use this run.\n")
                raise RuntimeError("Model state changed; quarantine this run")
            ledger.finish_session(session, time.perf_counter()-session_start, "state_verified")
            if len(ledger.completed) == len(plan):
                export_complete(ledger, problems, bank, args.out)
                status = "complete_state_verified"
                print("Complete matrix exported.")
            else:
                status = "checkpoint_state_verified"
                print(f"Checkpoint saved: {len(ledger.completed)}/{len(plan)}. Do not analyse partial accuracy.")
        finally:
            if session is not None:
                ledger.finish_session(session, time.perf_counter()-session_start, status)
            ledger.close()

if __name__ == "__main__":
    main()
