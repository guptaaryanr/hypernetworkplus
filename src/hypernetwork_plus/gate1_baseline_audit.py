"""Rescore historical calibration outputs diagnostically without neural execution."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from .diagnostics import score_diagnostics
from .gate1_analysis import diagnostics
from .gate1_data import features, sha256
from .problems import read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    meta = json.loads((a.run/"run.json").read_text())
    if meta["dataset_sha256"] != sha256(a.data):
        raise RuntimeError("Calibration dataset mismatch")
    ds = read_jsonl(a.data)
    lookup = {p["id"]:p for p in ds}
    raw = read_jsonl(a.run/"rows.jsonl")
    if len(raw) != len(ds) or len({x["id"] for x in raw}) != len(ds) or set(lookup) != {x["id"] for x in raw}:
        raise RuntimeError("Calibration row coverage mismatch")
    scored, groups = [], defaultdict(list)
    for r in raw:
        p = lookup[r["id"]]
        d = score_diagnostics(p, r["text"])
        if any(r[k] != d[k] for k in ("prediction", "correct", "valid", "parse_status")) or r["answer"] != p["answer"]:
            raise RuntimeError("Historical strict score changed")
        row = {**r, **d, "difficulty": features(p), "episode_seconds": r["seconds"]}
        scored.append(row)
        groups[p["family"]].append(row)
    report = {"original_run":str(a.run), "dataset_sha256":sha256(a.data),
              "original_rows_sha256":sha256(a.run/"rows.jsonl"),
              "strict_scores_unchanged":True, "overall":diagnostics(scored),
              "by_family":{f:diagnostics(rs) for f,rs in groups.items()},
              "invalid_cases":[{k:r[k] for k in ("id", "family", "answer", "text", "hit_token_cap", "secondary_prediction", "secondary_source", "secondary_correct")} for r in scored if not r["valid"]],
              "trace_errors":[{k:r[k] for k in ("id", "trace_wrong_nodes", "trace_ambiguous_nodes", "first_observed_wrong_node")} for r in scored]}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x") as f:
        json.dump(report,f,indent=2)
    print(json.dumps(report["overall"],indent=2))

if __name__ == "__main__":
    main()
