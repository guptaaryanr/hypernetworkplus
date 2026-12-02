"""Gate 1F: fit and lock diagnostic policies using discovery only."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .bank import intervention_bank
from .gate1_protocol import sha_file
from .gate1_store import hash_object, matrix
from .problems import DEVELOPMENT, read_jsonl, render
from .scoring import parse

FAMILIES = tuple(sorted(f"{t}/{r}" for t, r in DEVELOPMENT))
POLICIES = ("null", "static", "family", "regime", "topology", "numeric", "numeric_depth")
NUMERIC = ("max_abs_literal", "max_abs_operand", "max_abs_intermediate",
           "mean_abs_intermediate", "negative_intermediates", "zero_intermediates",
           "negative_operands", "answer_digits", "max_intermediate_digits")
LOG_FIELDS = frozenset(NUMERIC[:4])
RIDGE = 10.0
VERSION = "g1f-policy-v1"


def feature_vector(p, nested=False):
    d = p["difficulty"]
    x = [math.log1p(d[k]) if k in LOG_FIELDS else float(d[k]) for k in NUMERIC]
    if nested:
        pos, depth = d["special_op_position"], d["special_op_depth"]
        x.extend([float(d["dependency_depth"]), float(pos is not None),
                  float(-1 if pos is None else pos), float(0 if depth is None else depth)])
    return x


def ridge_fit(problems, U, nested=False):
    X = np.asarray([feature_vector(p, nested) for p in problems], dtype=np.float64)
    Y = np.asarray(U, dtype=np.float64)
    mu, scale = X.mean(axis=0), X.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    Z = (X-mu)/scale
    intercept = Y.mean(axis=0)
    coef = np.linalg.solve(Z.T@Z + RIDGE*np.eye(Z.shape[1]), Z.T@(Y-intercept))
    return {"nested": nested, "mean": mu.tolist(), "scale": scale.tolist(),
            "intercept": intercept.tolist(), "coef": coef.tolist(), "ridge": RIDGE}


def fit_policies(problems, U, bank):
    """Tie-break by the immutable bank ordering, null first."""
    if not problems or len(problems) != len(U):
        raise ValueError("Invalid discovery dimensions")
    Y = np.asarray(U, dtype=np.float64)
    ids = [a["id"] for a in bank]
    if Y.shape != (len(problems),len(ids)) or not np.isin(Y,[0,1]).all():
        raise ValueError("Expected binary Cartesian matrix")
    result = {"null": "null", "static": ids[int(np.argmax(Y.sum(axis=0)))]}
    for name, key in (("family", "family"), ("regime", "regime"), ("topology", "topology")):
        groups = defaultdict(list)
        for i, p in enumerate(problems):
            groups[p[key]].append(i)
        result[name] = {k: ids[int(np.argmax(Y[v].sum(axis=0)))] for k,v in sorted(groups.items())}
    result["numeric"] = ridge_fit(problems, Y)
    result["numeric_depth"] = ridge_fit(problems, Y, True)
    return result


def select(p, lock, policy):
    spec = lock["policies"][policy]
    if policy in ("null", "static"):
        return spec
    if policy in ("family", "regime", "topology"):
        return spec[p[policy]]
    if policy not in ("numeric", "numeric_depth"):
        raise ValueError(policy)
    z = (np.asarray(feature_vector(p, spec["nested"]))-spec["mean"])/spec["scale"]
    pred = np.asarray(spec["intercept"]) + z @ np.asarray(spec["coef"])
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite selector score")
    # Treat round-off ties as ties; earliest canonical action wins.
    j = int(np.flatnonzero(pred >= pred.max()-1e-12)[0])
    return lock["bank"][j]["id"]


def verify_discovery(data, run):
    complete = json.loads((run/"complete.json").read_text())
    meta = json.loads((run/"run.json").read_text())
    cfg = meta["config"]
    if (run/"QUARANTINE").exists() or not complete["complete"]:
        raise RuntimeError("Discovery is not complete and usable")
    if meta["config_sha256"] != hash_object(cfg) or cfg["data_sha256"] != sha_file(data):
        raise RuntimeError("Discovery configuration or dataset mismatch")
    for name,key in (("rows.jsonl","rows_sha256"),("correctness_matrix.csv","matrix_sha256"),
                     ("response_matrix.csv","response_matrix_sha256")):
        if sha_file(run/name) != complete[key]:
            raise RuntimeError(f"Discovery export hash mismatch: {name}")
    bank = intervention_bank()
    if cfg["protocol"]["bank"] != bank:
        raise RuntimeError("Discovery bank mismatch")
    problems, rows = read_jsonl(data), read_jsonl(run/"rows.jsonl")
    if Counter(p["family"] for p in problems) != Counter({f:32 for f in FAMILIES}):
        raise RuntimeError("Wrong discovery family counts")
    if any(p["split"] != "discovery" or p["master_seed"] != 310001 for p in problems):
        raise RuntimeError("Not the locked discovery dataset")
    if len(rows) != 4800 or complete["n_results"] != 4800:
        raise RuntimeError("Incomplete discovery")
    pmap = {p["id"]:p for p in problems}
    for row in rows:
        p = pmap[row["id"]]
        value,_ = parse(row["text"],p["modulus"])
        if (row["prediction"] != value or row["correct"] != (value == p["answer"]) or
            row["valid"] != (value is not None) or row["answer"] != p["answer"] or
            row["family"] != p["family"] or row["prompt"] != render(p,"equations","compact")):
            raise RuntimeError("Discovery raw row/scoring mismatch")
    U = matrix(rows,problems,bank)
    ids = [a["id"] for a in bank]
    with (run/"correctness_matrix.csv").open(newline="") as f:
        rr = list(csv.reader(f))
    expect = [["id","family",*ids]] + [[p["id"],p["family"],*map(str,u)] for p,u in zip(problems,U)]
    if rr != expect:
        raise RuntimeError("Discovery matrix disagrees with raw results")
    with (run/"response_matrix.csv").open(newline="") as f:
        rr = list(csv.reader(f))
    expect = [["id","family",*ids]] + [[p["id"],p["family"],*map(str,[v-u[0] for v in u])] for p,u in zip(problems,U)]
    if rr != expect:
        raise RuntimeError("Discovery response matrix disagrees with raw results")
    return problems,U,bank


def lock_policies(data,run,out):
    problems,U,bank = verify_discovery(data,run)
    policies = fit_policies(problems,U,bank)
    source = [data,run/"run.json",run/"complete.json",run/"rows.jsonl",
              run/"correctness_matrix.csv",run/"response_matrix.csv"]
    lock = {"version":VERSION,"discovery_data":str(data),"discovery_run":str(run),
            "source_sha256":{str(p):sha_file(p) for p in source},"bank":bank,
            "policies":policies,"numeric_features":list(NUMERIC),"ridge":RIDGE,
            "policy_names":list(POLICIES),"n_training":len(problems),
            "note":"Discovery-only fitted policies. Reference-derived numeric features are privileged diagnostics."}
    action_index = {a["id"]:j for j,a in enumerate(bank)}
    lock["discovery_descriptive_correct"] = {name:sum(u[action_index[select(p,lock,name)]] for p,u in zip(problems,U)) for name in POLICIES}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x") as f:
        json.dump(lock,f,indent=2,sort_keys=True,allow_nan=False)
    print(json.dumps({"locked":str(out),"discovery_only_correct":lock["discovery_descriptive_correct"],
                      "static":policies["static"],"family":policies["family"],"regime":policies["regime"],"topology":policies["topology"]},indent=2))


def load_lock(path):
    lock = json.loads(Path(path).read_text())
    if (lock["version"] != VERSION or lock["bank"] != intervention_bank() or
        lock["policy_names"] != list(POLICIES) or lock["numeric_features"] != list(NUMERIC) or lock["ridge"] != RIDGE):
        raise RuntimeError("Unexpected policy lock")
    if lock["n_training"] != 192 or lock["policies"]["null"] != "null":
        raise RuntimeError("Incorrect discovery lock")
    for p,h in lock["source_sha256"].items():
        if sha_file(p) != h:
            raise RuntimeError(f"Policy source changed: {p}")
    return lock


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--run",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    lock_policies(a.data,a.run,a.out)


if __name__ == "__main__":
    main()
