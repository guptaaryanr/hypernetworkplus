"""Paired independent validation and preselected budget-sensitivity reports.
These are development estimates, not confirmatory H1 tests.
"""
import argparse
import json
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np

from .gate1_analysis import diagnostics
from .gate1_policies import POLICIES, load_lock, select
from .gate1_protocol import sha_file
from .gate1_validation import complete_meta, stage_plan, validate_data
from .problems import read_jsonl, render
from .scoring import parse

BOOTSTRAP_SEED = 91001
BOOTSTRAP_DRAWS = 10000


def bootstrap_indices(problems, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    groups=defaultdict(list)
    for i,p in enumerate(problems): groups[p["family"]].append(i)
    rng=np.random.default_rng(seed)
    return np.concatenate([rng.choice(indices,size=(draws,len(indices)),replace=True)
                           for _,indices in sorted(groups.items())],axis=1)


def contrast(a,b,indices):
    d=np.asarray(a,dtype=float)-np.asarray(b,dtype=float)
    if not len(d) or not np.isin(d,[-2,-1,0,1,2]).all(): raise ValueError("Invalid paired differences")
    boot=d[indices].mean(axis=1)
    return {"n":len(d),"delta_pp":100*float(d.mean()),
            "ci95_pp":[100*float(x) for x in np.quantile(boot,[.025,.975])],
            "positive":int((d>0).sum()),"negative":int((d<0).sum()),
            "discordant":int((d!=0).sum()),"discordance_rate":float((d!=0).mean())}


def load_rows(run,data,lock_path,stage,lock,problems):
    cfg,complete=complete_meta(run,data,lock_path,stage)
    ps,plan=stage_plan(problems,lock,stage)
    if cfg["n_cells"]!=len(plan) or complete["n_results"]!=len(plan): raise RuntimeError("Wrong result count")
    from .gate1_store import hash_object
    if cfg["plan_sha256"]!=hash_object(plan): raise RuntimeError("Plan mismatch")
    if stage=="validation":
        for name,key in (("correctness_matrix.csv","matrix_sha256"),("response_matrix.csv","response_matrix_sha256")):
            if sha_file(run/name)!=complete[key]: raise RuntimeError("Matrix hash mismatch")
    rows=read_jsonl(run/"rows.jsonl")
    table={}; pmap={p["id"]:p for p in ps}; bank={a["id"]:a for a in lock["bank"]}
    for row in rows:
        key=(row["id"],row["intervention_id"])
        if key in table or row["ordinal"]<0 or row["ordinal"]>=len(plan) or plan[row["ordinal"]]!=key: raise RuntimeError("Duplicate or unexpected cell")
        p=pmap[row["id"]]; value,_=parse(row["text"],p["modulus"])
        if (row["prediction"]!=value or row["correct"]!=(value==p["answer"]) or row["valid"]!=(value is not None)
            or row["answer"]!=p["answer"] or row["family"]!=p["family"] or row["prompt"]!=render(p,"equations","compact")
            or row["intervention"]!=bank[row["intervention_id"]]): raise RuntimeError("Raw result mismatch")
        table[key]=row
    if set(table)!=set(plan): raise RuntimeError("Incomplete results")
    return ps,table


def policy_rows(problems,table,lock):
    return {name:[table[(p["id"],select(p,lock,name))] for p in problems] for name in POLICIES}


def metric_rows(rows):
    result=diagnostics(rows)
    result["output_claim_coverage"]=sum("v5" in r["trace_claims"] for r in rows)/len(rows)
    result["output_claim_accuracy_all"]=sum(r["trace_claims"].get("v5")==r["answer"] for r in rows)/len(rows)
    result["selected_action_counts"]=dict(Counter(r["intervention_id"] for r in rows))
    return result


def matched_difficulty(problems,selected):
    strata=defaultdict(lambda:defaultdict(list))
    for i,p in enumerate(problems):
        d=p["difficulty"]; m=d["max_abs_operand"]; n=d["negative_intermediates"]
        key=(p["regime"],0 if m<10 else 1 if m<100 else 2,0 if n==0 else 1 if n<=2 else 2,min(d["answer_digits"],3))
        strata[key][p["family"]].append(i)
    report={}
    for regime in ("additive","conditional","multiplicative"):
        pairs=0; sums=defaultdict(float); common=0; cells=0
        for key,groups in strata.items():
            if key[0]!=regime or len(groups)!=2: continue
            w=min(map(len,groups.values())); pairs+=w; cells+=1; common+=sum(map(len,groups.values()))
            for indices in groups.values():
                for name in POLICIES:
                    sums[name]+=w*sum(selected[name][i]["correct"] for i in indices)/len(indices)
        report[regime]={"matched_pairs_weight":pairs,"common_support_rows":common,"common_strata":cells,
                        "weighted_accuracy":{name:sums[name]/(2*pairs) for name in POLICIES} if pairs else None}
    return report


def evaluate_validation(problems,table,lock):
    chosen=policy_rows(problems,table,lock)
    idx=bootstrap_indices(problems)
    strict={k:np.array([r["correct"] for r in v],dtype=int) for k,v in chosen.items()}
    secondary={k:np.array([r["secondary_correct"] for r in v],dtype=int) for k,v in chosen.items()}
    comparisons=[(name,base) for name in POLICIES for base in ("null","static") if name!=base]
    comparisons.extend(("family",x) for x in ("regime","topology","numeric","numeric_depth"))
    comparisons.extend(("regime",x) for x in ("numeric","numeric_depth"))
    by_action={a["id"]:[table[(p["id"],a["id"])] for p in problems] for a in lock["bank"]}
    return {"status":"INDEPENDENT DEVELOPMENT VALIDATION ONLY; not confirmatory H1",
            "n":len(problems),"bootstrap":{"draws":BOOTSTRAP_DRAWS,"seed":BOOTSTRAP_SEED,"unit":"instance; resampled within family","interval":"two-sided percentile; descriptive"},
            "policies":{k:metric_rows(v) for k,v in chosen.items()},
            "by_family":{f:{k:metric_rows([r for r in v if r["family"]==f]) for k,v in chosen.items()} for f in sorted({p["family"] for p in problems})},
            "paired":{f"{a}_vs_{b}":{"strict":contrast(strict[a],strict[b],idx),"secondary":contrast(secondary[a],secondary[b],idx)} for a,b in comparisons},
            "family_vs_all_static":{aid:contrast(strict["family"],[r["correct"] for r in rs],idx) for aid,rs in by_action.items()},
            "regime_vs_all_static":{aid:contrast(strict["regime"],[r["correct"] for r in rs],idx) for aid,rs in by_action.items()},
            "all_static_diagnostics":{aid:metric_rows(rs) for aid,rs in by_action.items()},
            "difficulty_common_support":matched_difficulty(problems,chosen)}


def evaluate_sensitivity(problems,table128,table256,lock):
    a=policy_rows(problems,table128,lock); b=policy_rows(problems,table256,lock)
    idx=bootstrap_indices(problems)
    out={"status":"PRESELECTED PAIRED BUDGET SENSITIVITY; not confirmatory H1","n":len(problems),
         "at128":{k:metric_rows(v) for k,v in a.items()},"at256":{k:metric_rows(v) for k,v in b.items()},"paired":{}}
    for policy in ("static","family","regime","topology","numeric","numeric_depth"):
        for comparator in ("null","static"):
            if policy==comparator: continue
            A=np.array([r["correct"] for r in a[policy]],dtype=int); B=np.array([r["correct"] for r in a[comparator]],dtype=int)
            C=np.array([r["correct"] for r in b[policy]],dtype=int); D=np.array([r["correct"] for r in b[comparator]],dtype=int)
            out["paired"][f"{policy}_vs_{comparator}"]={"at128":contrast(A,B,idx),"at256":contrast(C,D,idx),"change_in_gain":contrast(C-D,A-B,idx)}
    return out


def main():
    ap=argparse.ArgumentParser()
    for name in ("data","policies","run","out"): ap.add_argument("--"+name,type=Path,required=True)
    ap.add_argument("--sensitivity",type=Path)
    args=ap.parse_args()
    lock=load_lock(args.policies); problems,_=validate_data(args.data,lock)
    ps,table=load_rows(args.run,args.data,args.policies,"validation",lock,problems)
    if args.sensitivity:
        subset,table256=load_rows(args.sensitivity,args.data,args.policies,"sensitivity",lock,problems)
        cfg,_=complete_meta(args.sensitivity,args.data,args.policies,"sensitivity")
        if cfg["full_validation_complete_sha256"]!=sha_file(args.run/"complete.json"): raise RuntimeError("Sensitivity belongs to a different validation run")
        report=evaluate_sensitivity(subset,table,table256,lock)
    else:
        report=evaluate_validation(ps,table,lock)
    report.update(data_sha256=sha_file(args.data),policies_sha256=sha_file(args.policies),validation_complete_sha256=sha_file(args.run/"complete.json"))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x") as f: json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps({"status":report["status"],"n":report["n"],"paired":{k:v for k,v in report["paired"].items() if k in ("family_vs_static","regime_vs_static","family_vs_regime","numeric_vs_static","numeric_depth_vs_static")}},indent=2))

if __name__=="__main__": main()
