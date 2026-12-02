"""Descriptive discovery analysis, not an H1 significance test.
Never optimise or report a confirmatory claim on discovery rows.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from .bank import intervention_bank
from .gate1_protocol import sha_file
from .gate1_store import matrix
from .problems import read_jsonl


def mean(values):
    vals = list(values)
    return sum(vals)/len(vals) if vals else None


def opportunity(values, families):
    """Empirical oracle decomposition on a *complete* deterministic binary matrix."""
    n = len(values)
    if not n or len(families) != n or not values[0]:
        raise ValueError("Invalid dimensions")
    m = len(values[0])
    if any(len(row) != m or any(x not in (0,1) for x in row) for row in values):
        raise ValueError("Expected rectangular binary matrix")
    groups = defaultdict(list)
    for row, family in zip(values, families):
        groups[family].append(row)
    static = [mean(row[j] for row in values) for j in range(m)]
    best_static = max(range(m), key=lambda j: static[j])
    # Tie order fixed: null first, then the canonical bank order.
    family_scores = {f: [mean(row[j] for row in rows) for j in range(m)] for f,rows in groups.items()}
    family_choices = {f: max(range(m), key=lambda j: score[j]) for f,score in family_scores.items()}
    vs = static[best_static]
    vf = sum(len(rows)*family_scores[f][family_choices[f]] for f, rows in groups.items())/n
    vi = mean(max(row) for row in values)
    return {"null": static[0], "V_static_empirical": vs, "V_structure_empirical": vf,
            "V_instance_empirical": vi, "G_struct_empirical": vf-vs,
            "G_within_empirical": vi-vf, "G_org_empirical": vi-vs,
            "static_index": best_static, "family_indices": family_choices,
            "warning": "Hindsight maxima are descriptive; policies require independent validation."}


def diagnostics(rows):
    valid = [r for r in rows if r["valid"]]
    return {"n": len(rows), "accuracy": mean(r["correct"] for r in rows),
            "valid_rate": mean(r["valid"] for r in rows),
            "accuracy_given_valid": mean(r["correct"] for r in valid),
            "secondary_accuracy": mean(r["secondary_correct"] for r in rows),
            "secondary_valid_rate": mean(r["secondary_valid"] for r in rows),
            "trace_coverage": mean(r["trace_parsed_nodes"]/r["trace_total_nodes"] for r in rows),
            "trace_correct_fraction_all_nodes": mean(r["trace_correct_nodes"]/r["trace_total_nodes"] for r in rows),
            "trace_accuracy_given_parsed": (sum(r["trace_correct_nodes"] for r in rows)/sum(r["trace_parsed_nodes"] for r in rows))
                if sum(r["trace_parsed_nodes"] for r in rows) else None,
            "token_cap_rate": mean(r["hit_token_cap"] for r in rows),
            "mean_generated_tokens": mean(r["generated_tokens"] for r in rows),
            "mean_prompt_tokens": mean(r["prompt_tokens"] for r in rows),
            "mean_seconds": mean(r["seconds"] for r in rows),
            "mean_episode_seconds": mean(r["episode_seconds"] for r in rows)}


def difficulty_strata(problems, values, bank):
    """Predefined coarse strata of numeric burden. Report support, no causal claim.
    Depth and operation location remain separate design variables (potential mechanisms).
    """
    strata = defaultdict(lambda: defaultdict(list))
    for p,row in zip(problems, values):
        d = p["difficulty"]
        magnitude = d["max_abs_operand"]
        mag_bin = "0-9" if magnitude < 10 else ("10-99" if magnitude < 100 else "100+")
        neg_bin = "0" if not d["negative_intermediates"] else ("1-2" if d["negative_intermediates"] <= 2 else "3+")
        key = f"{p['regime']}|operand:{mag_bin}|neg:{neg_bin}|answer_digits:{min(d['answer_digits'],3)}"
        strata[key][p["family"]].append(row)
    return {k:{f:{"n":len(rs), "accuracy_by_action":{a["id"]:mean(row[j] for row in rs) for j,a in enumerate(bank)}}
               for f,rs in groups.items()} for k,groups in sorted(strata.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if (a.run/"QUARANTINE").exists():
        raise RuntimeError("Quarantined run")
    complete = json.loads((a.run/"complete.json").read_text())
    cfg = json.loads((a.run/"run.json").read_text())["config"]
    if not complete["complete"] or complete["rows_sha256"] != sha_file(a.run/"rows.jsonl") or cfg["data_sha256"] != sha_file(a.data):
        raise RuntimeError("Run/data mismatch or incomplete run")
    problems, rows, bank = read_jsonl(a.data), read_jsonl(a.run/"rows.jsonl"), intervention_bank()
    if bank != cfg["protocol"]["bank"]:
        raise RuntimeError("Bank mismatch")
    values = matrix(rows, problems, bank)
    result = opportunity(values, [p["family"] for p in problems])
    selected = {"static": bank[result["static_index"]]["id"],
                "family": {f: bank[j]["id"] for f,j in result["family_indices"].items()}}
    by_action = defaultdict(list)
    by_pair = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_action[row["intervention_id"]].append(row)
        by_pair[row["family"]][row["intervention_id"]].append(row)
    report = {"status":"DISCOVERY ONLY; not a Gate 1 pass", "data_sha256":sha_file(a.data),
              "rows_sha256":complete["rows_sha256"], "opportunity":result,
              "discovery_selected_policies":selected,
              "by_action":{k:diagnostics(v) for k,v in by_action.items()},
              "by_family_and_action":{f:{k:diagnostics(v) for k,v in d.items()} for f,d in by_pair.items()},
              "difficulty_strata":difficulty_strata(problems, values, bank)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x") as f:
        json.dump(report,f,indent=2)
    print(json.dumps({"status":report["status"], "opportunity":result, "discovery_selected_policies":selected},indent=2))

if __name__ == "__main__":
    main()
