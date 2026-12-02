"""Independent Gate 1F full-bank runner and locked 256-token sensitivity check.
No modifications to the discovery runner or its preflight-hashed source files.
"""
import argparse
import json
import subprocess
import fcntl
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .bank import intervention_bank, apply_intervention, layer_map, valid_hook_counts
from .diagnostics import score_diagnostics
from .gate1_data import audit, features, signatures
from .gate1_policies import FAMILIES, POLICIES, load_lock, select
from .gate1_protocol import PRIMARY, TOKENS, STYLE, RESPONSE, protocol, sha_file, git_head, assert_committed
from .gate1_store import Ledger, schedule, hash_object
from .problems import read_jsonl, render
from .gate1 import export_complete

VALIDATION_SEED=320001
VALIDATION_ORDER=82001
SENSITIVITY_ORDER=82501
SENSITIVITY_SEED=82502
SENSITIVITY_PER_FAMILY=16
HOURS={"validation":12.0,"sensitivity":4.0}
NEW_FILES=("src/hypernetwork_plus/gate1_policies.py","src/hypernetwork_plus/gate1_validation.py",
           "src/hypernetwork_plus/gate1_validation_analysis.py","tests/test_gate1_validation.py","docs/gate1_validation_protocol.md")


def require_committed(paths):
    names = [str(p) for p in paths]
    for p in names:
        subprocess.run(["git","ls-files","--error-unmatch",p],check=True,stdout=subprocess.DEVNULL)
    if subprocess.run(["git","diff","HEAD","--quiet","--",*names]).returncode:
        raise RuntimeError("Commit and freeze validation source, policy lock, and data first")


def validate_data(data,lock):
    mp=data.with_suffix(".audit.json")
    manifest=json.loads(mp.read_text())
    if (manifest["dataset_sha256"] != sha_file(data) or manifest["stage"] != "validation" or
        manifest["master_seed"] != VALIDATION_SEED or manifest["template_disjoint"]):
        raise RuntimeError("Wrong validation dataset or manifest")
    required=set(Path("data/calibration").glob("*.jsonl"))|{Path(lock["discovery_data"])}
    exclusions={Path(p):h for p,h in manifest["excluded_files"].items()}
    if not required.issubset(exclusions):
        raise RuntimeError("Validation must exclude all calibration and discovery records")
    prior=[]
    for p,h in exclusions.items():
        if sha_file(p)!=h: raise RuntimeError(f"Exclusion changed: {p}")
        prior.extend(read_jsonl(p))
    ps=read_jsonl(data)
    if Counter(p["family"] for p in ps)!=Counter({f:32 for f in FAMILIES}):
        raise RuntimeError("Expected 192 balanced validation instances")
    check=audit(ps,prior)
    for k in ("id","graph_key","expression_key"):
        if check["overlap_rows"][k] or check["within_duplicate_rows"][k]:
            raise RuntimeError(f"Validation collision: {k}")
    for p in ps:
        if (p["split"]!="validation" or p["master_seed"]!=VALIDATION_SEED or
            p["modulus"] is not None or p["node_count"]!=6 or p["literal_bound"]!=13 or
            p["difficulty"]!=features(p) or any(p[k]!=v for k,v in signatures(p).items())):
            raise RuntimeError("Invalid validation problem or metadata")
        if any(select(p,lock,name) not in {a["id"] for a in lock["bank"]} for name in POLICIES):
            raise RuntimeError("Invalid locked action")
    return ps,mp


def sensitivity_subset(problems):
    """IDs selected without outcomes, stratified, before validation is run."""
    groups=defaultdict(list)
    for p in problems: groups[p["family"]].append(p)
    result=[]
    for family,ps in sorted(groups.items()):
        if len(ps)<SENSITIVITY_PER_FAMILY: raise ValueError("Insufficient family cases")
        result.extend(sorted(ps,key=lambda p:hash_object([SENSITIVITY_SEED,p["id"]]))[:SENSITIVITY_PER_FAMILY])
    return result


def stage_plan(problems,lock,stage):
    bank=lock["bank"]
    if stage=="validation":
        return problems,schedule(problems,bank,VALIDATION_ORDER)
    ps=sensitivity_subset(problems)
    wanted={p["id"]:{select(p,lock,name) for name in POLICIES} for p in ps}
    plan=[(p,a) for p,a in schedule(ps,bank,SENSITIVITY_ORDER) if a in wanted[p]]
    if len(set(plan))!=sum(map(len,wanted.values())): raise RuntimeError("Incomplete sensitivity plan")
    return ps,plan


def complete_meta(run,data,policy_path,stage):
    if (run/"QUARANTINE").exists(): raise RuntimeError("Quarantined run")
    complete=json.loads((run/"complete.json").read_text())
    meta=json.loads((run/"run.json").read_text())
    cfg=meta["config"]
    if (not complete["complete"] or cfg["stage"]!=stage or meta["config_sha256"]!=hash_object(cfg) or
        cfg["data_sha256"]!=sha_file(data) or cfg["policies_sha256"]!=sha_file(policy_path) or
        complete["rows_sha256"]!=sha_file(run/"rows.jsonl")):
        raise RuntimeError("Incomplete/incompatible validation result")
    return cfg,complete


def longer_budget_preflight(s,actions,out):
    """Exercise every distinct sensitivity action at 256 tokens on a fixed old prompt.
    Technical only: never score or save generated answers.
    """
    from .integrity import state_digest
    p=read_jsonl("data/calibration/check_n6_compact.jsonl")[0]
    prompt=render(p,STYLE,RESPONSE)
    before=state_digest(s.model)
    base=s.generate(prompt,256)
    report=[]
    for a in actions:
        layers=[] if a["id"]=="null" else layer_map(len(s.layers))[a["region"]]
        with apply_intervention(s,a,audit=True) as observed:
            audited=s.generate(prompt,256)
        with apply_intervention(s,a,audit=False) as plain:
            other=s.generate(prompt,256)
        restored=s.generate(prompt,256)
        checks={"hook_counts":valid_hook_counts(observed,layers) and valid_hook_counts(plain,layers),
                "audit_equivalence":audited["token_ids"]==other["token_ids"],
                "restore":base["token_ids"]==restored["token_ids"]}
        report.append({"action":a["id"],"checks":checks})
    after=state_digest(s.model)
    passed=before==after and all(all(r["checks"].values()) for r in report)
    with out.open("x") as f: json.dump({"pass":passed,"state_before":before,"state_after":after,"checks":report},f,indent=2)
    if not passed: raise RuntimeError("256-token technical preflight failed")


def sparse_export(ledger,out,ps,plan):
    ledger.require_complete()
    rows=ledger.rows()
    if {(r["id"],r["intervention_id"]) for r in rows}!=set(plan) or len(rows)!=len(plan):
        raise RuntimeError("Incomplete sensitivity cells")
    path=out/"rows.jsonl"; tmp=out/"rows.jsonl.tmp"
    tmp.write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in rows)); tmp.replace(path)
    report={"complete":True,"stage":"sensitivity","n_problems":len(ps),"n_results":len(rows),
            "rows_sha256":sha_file(path),"completed_episode_hours":ledger.spent()/3600,
            "recorded_active_hours_at_export":ledger.active_spent()/3600}
    tmp=out/"complete.json.tmp"; tmp.write_text(json.dumps(report,indent=2)); tmp.replace(out/"complete.json")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--stage",choices=["validation","sensitivity"],default="validation")
    for p in ("data","preflight","policies","out"): ap.add_argument("--"+p,type=Path,required=True)
    ap.add_argument("--full-validation",type=Path)
    ap.add_argument("--resume",action="store_true")
    ap.add_argument("--max-new-calls",type=int)
    a=ap.parse_args()
    if a.max_new_calls is not None and a.max_new_calls<1: ap.error("Positive call limit required")
    if (a.stage=="sensitivity") != (a.full_validation is not None): ap.error("Sensitivity requires --full-validation; validation does not")
    assert_committed()
    lock=load_lock(a.policies)
    all_ps,mp=validate_data(a.data,lock)
    require_committed([*NEW_FILES,a.policies,a.data,mp])
    ps,plan=stage_plan(all_ps,lock,a.stage)
    preflight=json.loads(a.preflight.read_text())
    if (not preflight["pass"] or not preflight["projection_below_budget"] or not preflight["state_unchanged"] or
        len(preflight["checks"])!=24 or not all(c["pass"] for c in preflight["checks"])):
        raise RuntimeError("Full-bank technical preflight did not pass")
    if a.full_validation:
        full_cfg,_=complete_meta(a.full_validation,a.data,a.policies,"validation")
        if full_cfg["tokens"]!=128: raise RuntimeError("Missing matched 128-token run")
    a.out.mkdir(parents=True,exist_ok=a.resume)
    if (a.out/"QUARANTINE").exists(): raise RuntimeError("Quarantined run")
    with (a.out/"runner.lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        start=time.perf_counter(); started=datetime.now(timezone.utc).isoformat()
        from .solver import Solver
        from .integrity import state_digest
        s=Solver(PRIMARY["alias"],PRIMARY["device"],PRIMARY["dtype"],PRIMARY["threads"])
        base=protocol(s)
        if hash_object(base)!=preflight["protocol_sha256"] or base!=preflight["protocol"]:
            raise RuntimeError("Original preflight no longer matches frozen model/source")
        state=state_digest(s.model)
        if state!=preflight["state_before"]: raise RuntimeError("Model state mismatch")
        tokens=TOKENS if a.stage=="validation" else 256
        bank=intervention_bank(); actions={x["id"]:x for x in bank}
        cfg={"stage":a.stage,"protocol":base,"tokens":tokens,"data_sha256":sha_file(a.data),
             "manifest_sha256":sha_file(mp),"preflight_sha256":sha_file(a.preflight),
             "policies_sha256":sha_file(a.policies),"plan_sha256":hash_object(plan),"n_cells":len(plan),
             "n_problems":len(ps),"state_sha256":state,"active_budget_hours":HOURS[a.stage],
             "validation_code_hashes":{p:sha_file(p) for p in NEW_FILES}}
        if a.full_validation: cfg["full_validation_complete_sha256"]=sha_file(a.full_validation/"complete.json")
        ledger=Ledger(a.out/"ledger.sqlite3",cfg,plan,resume=a.resume)
        session=None; status="interrupted_or_failed"; prior=ledger.active_spent()
        try:
            warm=s.generate("Return only the integer 1.",tokens)
            session=ledger.add_session(started,{"git_revision":git_head(),"warmup_seconds":warm["seconds"]},time.perf_counter()-start)
            (a.out/"run.json").write_text(json.dumps({"config":cfg,"config_sha256":hash_object(cfg)},indent=2))
            if a.stage=="sensitivity":
                longer_budget_preflight(s,[actions[k] for k in sorted({aid for _,aid in plan})],a.out/f"technical_session_{session}.json")
            by_id={p["id"]:p for p in ps}; n_new=0
            for ordinal in ledger.pending():
                if prior+time.perf_counter()-start>=HOURS[a.stage]*3600 or (a.max_new_calls is not None and n_new>=a.max_new_calls): break
                pid,aid=plan[ordinal]; p,x=by_id[pid],actions[aid]
                prompt=render(p,STYLE,RESPONSE)
                layers=[] if aid=="null" else layer_map(len(s.layers))[x["region"]]
                begin=time.perf_counter()
                with apply_intervention(s,x,audit=False) as observed: y=s.generate(prompt,tokens)
                if not valid_hook_counts(observed,layers): raise RuntimeError("Intervention hook count invalid")
                row={"ordinal":ordinal,"session":session,"id":pid,"family":p["family"],"template_id":p["template_id"],"template_key":p["template_key"],
                     "intervention_id":aid,"intervention":x,"targeted_layers":layers,"observed_hook_calls":observed["calls"],"observed_calls_by_layer":observed["calls_by_layer"],
                     "audit_enabled":False,"prompt":prompt,"answer":p["answer"],"difficulty":p["difficulty"],**y,**score_diagnostics(p,y["text"])}
                elapsed=time.perf_counter()-begin; row["episode_seconds"]=elapsed
                ledger.record(ordinal,row,elapsed,session,time.perf_counter()-start); n_new+=1
                if len(ledger.completed)%25==0 or len(ledger.completed)==len(plan): print(f"{len(ledger.completed)}/{len(plan)} cells",flush=True)
            if state_digest(s.model)!=state:
                (a.out/"QUARANTINE").write_text("Persistent model state changed\n")
                raise RuntimeError("Model state changed")
            ledger.finish_session(session,time.perf_counter()-start,"state_verified")
            if len(ledger.completed)==len(plan):
                if a.stage=="validation": export_complete(ledger,ps,bank,a.out)
                else: sparse_export(ledger,a.out,ps,plan)
                status="complete_state_verified"; print("Complete results exported.")
            else:
                status="checkpoint_state_verified"; print(f"Checkpoint saved: {len(ledger.completed)}/{len(plan)}. Do not inspect partial scores.")
        finally:
            if session is not None:
                ledger.finish_session(session,time.perf_counter()-start,status)
            ledger.close()

if __name__=="__main__": main()
