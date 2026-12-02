"""Bounded local training feasibility pilot. No scientific accuracy evaluation."""
import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import random
import subprocess
import time
import math
import torch

from .bank_b_lora import attach, trainables, param_count, project_all, RANKS, RELATIVE_CAP
from .problems import evaluate, render, read_jsonl, DEVELOPMENT
from .gate1_data import prepare, audit
from .gate1_protocol import PRIMARY_STATE_SHA, CALIBRATION_SHA, stable_model, assert_committed, sha_file, git_head

SEED=410001
N_PER_FAMILY=4
MICROSTEPS=24
ACCUM=4
LR=2e-4
BUDGET_SECONDS=1800
FUTURE_TRAIN_MICROSTEPS_R=4992 # six specialists 2304, full pool 2304, small pool 384
FUTURE_TRAIN_MICROSTEPS_6R=2304
FUTURE_TRAIN_HOURS=12


def target_text(problem):
    """Explicit exact compact trace + final label; stronger than final-only supervision."""
    if problem["modulus"] is not None:
        raise ValueError("Integer problems only")
    v=evaluate(problem["nodes"],None)
    if v[problem["output"]]!=problem["answer"]:
        raise ValueError("Reference mismatch")
    return "\n".join([f'{n["name"]} = {v[n["name"]]}' for n in problem["nodes"]]+[f'FINAL: {v[problem["output"]]}'])


def encode(solver, problem):
    """Use exact inference prefix; completion tokens and EOS only contribute loss."""
    p=render(problem,"equations","compact")
    ids=solver.inputs(p)["input_ids"][0].tolist()
    if not ids: raise ValueError("Empty prompt")
    completion=solver.tokenizer(target_text(problem),add_special_tokens=False)["input_ids"]
    eos=solver.eos[0] if isinstance(solver.eos,list) else solver.eos
    if eos is None or not completion: raise ValueError("Missing EOS/target")
    tail=list(completion)+[eos]
    if len(tail)>128 or len(ids)+len(tail)>384:
        raise RuntimeError("Unexpected sequence length; no truncation allowed")
    x=torch.tensor([ids+tail],dtype=torch.long,device=solver.device)
    labels=torch.tensor([[-100]*len(ids)+tail],dtype=torch.long,device=solver.device)
    return x,labels,len(ids),len(tail)


def source_hashes():
    files=[Path("src/hypernetwork_plus")/f for f in ("bank_b_lora.py","bank_b_pilot.py","solver.py","problems.py","gate1_data.py","gate1_protocol.py","integrity.py")]+[Path("configs/backbones.lock.json"),Path("docs/gate1_bank_b_protocol.md"),Path("tests/test_bank_b_pilot.py")]
    for p in files:
        subprocess.check_call(["git","ls-files","--error-unmatch",str(p)],stdout=subprocess.DEVNULL)
    subprocess.check_call(["git","diff","HEAD","--quiet","--",*map(str,files)])
    return {str(p):sha_file(p) for p in files}


def prepare_data(out):
    sources=sorted(Path("data/calibration").glob("*.jsonl"))+sorted(Path("data/gate1").glob("*.jsonl"))
    if not Path("data/gate1/discovery.jsonl") in sources or not Path("data/gate1/validation.jsonl") in sources:
        raise RuntimeError("Missing consumed datasets")
    prior=[p for f in sources for p in read_jsonl(f)]
    # Programmatic stage label; original CLI's choices are deliberately unchanged.
    rows=prepare(SEED,"bank_b_pilot",N_PER_FAMILY,6,13,prior)
    report=audit(rows,prior)
    if any(report[k][q] for k in ("overlap_rows","within_duplicate_rows") for q in ("id","graph_key","expression_key")):
        raise RuntimeError("Duplicate pilot data")
    if Counter(p["family"] for p in rows)!=Counter({f"{t}/{r}":N_PER_FAMILY for t,r in DEVELOPMENT}):
        raise RuntimeError("Unexpected pilot families")
    path=out/"pilot_data.jsonl"
    with path.open("x") as f:
        for p in rows: f.write(json.dumps(p,sort_keys=True)+"\n")
    report.update(dataset_sha256=sha_file(path),excluded_files={str(p):sha_file(p) for p in sources},seed=SEED)
    (out/"pilot_data.audit.json").write_text(json.dumps(report,indent=2))
    # Identical balanced, deterministic schedule for every rank.
    use=list(rows)
    random.Random(SEED+1).shuffle(use)
    assert len(use)==MICROSTEPS
    return path,use


def run_rank(s,rank,training,prompt,baseline_logits,baseline_tokens,deadline):
    from .integrity import state_digest
    record={"rank":rank,"pass":False,"microsteps":0,"updates":0,"losses":[],"step_seconds":[],"projection":[]}
    start=time.perf_counter()
    torch.cuda.empty_cache()
    s.sync(); torch.cuda.reset_peak_memory_stats()
    opt=None
    try:
        with attach(s.layers,rank,seed=SEED+10000) as adapters:
            ps=trainables(adapters); param_ids={id(p) for p in ps}
            record["trainable_parameters"]=param_count(adapters)
            record["target_modules"]=len(adapters)
            if len(adapters)!=72 or {id(p) for p in s.model.parameters() if p.requires_grad}!=param_ids:
                raise RuntimeError("Gradient isolation failure")
            zero_logits=s.logits(prompt)
            zero_tokens=s.generate(prompt,128)["token_ids"]
            if not torch.equal(zero_logits,baseline_logits) or zero_tokens!=baseline_tokens:
                raise RuntimeError("Zero adapter changed baseline")
            record["zero_identity"]=True
            record["initial_peak_reserved_mib"]=torch.cuda.max_memory_reserved()/2**20
            # Nonreentrant recomputation allows frozen inputs without forcing embedding gradients.
            s.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
            s.model.train()
            opt=torch.optim.AdamW(ps,lr=LR,weight_decay=0.0,foreach=False)
            opt.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            for i,p in enumerate(training):
                if time.perf_counter()>deadline: raise TimeoutError("Pilot active-time limit reached")
                s.sync(); t=time.perf_counter()
                x,y,nprompt,ntarget=encode(s,p)
                # HF causal loss may cast logits to FP32; pilot measures real cost.
                result=s.model(input_ids=x,attention_mask=torch.ones_like(x),labels=y,use_cache=False)
                loss=result.loss
                if not bool(torch.isfinite(loss)): raise RuntimeError("Nonfinite loss")
                value=float(loss.detach())
                (loss/ACCUM).backward()
                del result,loss,x,y
                record["microsteps"]+=1
                record["losses"].append(value)
                record.setdefault("token_counts",[]).append({"prompt":nprompt,"target":ntarget})
                if (i+1)%ACCUM==0:
                    if any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in ps):
                        raise RuntimeError("Missing/nonfinite adapter gradient")
                    if any(p.grad is not None for p in s.model.parameters() if id(p) not in param_ids):
                        raise RuntimeError("Base parameter received a gradient")
                    g=torch.nn.utils.clip_grad_norm_(ps,1.0,error_if_nonfinite=True)
                    if not math.isfinite(float(g)) or float(g)==0: raise RuntimeError("Invalid gradient norm")
                    opt.step(); opt.zero_grad(set_to_none=True)
                    project=project_all(adapters)
                    if project["max_relative_norm"]>RELATIVE_CAP*(1+1e-6):
                        raise RuntimeError("Update exceeded norm cap")
                    record["projection"].append(project); record["updates"]+=1
                s.sync(); record["step_seconds"].append(time.perf_counter()-t)
                print(f"rank {rank}: {i+1}/{MICROSTEPS} microsteps",flush=True)
            record["training_peak_allocated_mib"]=torch.cuda.max_memory_allocated()/2**20
            record["training_peak_reserved_mib"]=torch.cuda.max_memory_reserved()/2**20
            record["peak_reserved_mib"]=max(record["initial_peak_reserved_mib"],record["training_peak_reserved_mib"])
            record["mean_microstep_seconds"]=sum(record["step_seconds"])/len(record["step_seconds"])
            record["max_relative_norm"]=max(a.relative_norm() for a in adapters.values())
            s.model.eval(); s.model.gradient_checkpointing_disable()
            changed=s.logits(prompt)
            if not bool(torch.isfinite(changed).all()) or torch.equal(changed,baseline_logits):
                raise RuntimeError("Training failed to change finite logits")
            record["trained_logits_changed"]=True
            record["max_logit_change"]=float((changed-baseline_logits).abs().max())
            record["trained_generation_tokens"]=len(s.generate(prompt,128)["token_ids"])
            for a in adapters.values(): a.enabled=False
            record["disabled_identity"]=torch.equal(s.logits(prompt),baseline_logits) and s.generate(prompt,128)["token_ids"]==baseline_tokens
            if not record["disabled_identity"]: raise RuntimeError("Disabled adapter failed identity")
        record["pass"]=True
    except Exception as e:
        record["error"]=f"{type(e).__name__}: {e}"
        # OOM may be recoverable; other integrity failures are fatal to pilot.
        record["oom"]=isinstance(e,torch.cuda.OutOfMemoryError)
    finally:
        opt=None
        s.model.eval(); s.model.gradient_checkpointing_disable()
        gc.collect(); torch.cuda.empty_cache()
    s.sync()
    record["restored_state_sha256"]=state_digest(s.model)
    record["restored_logits_exact"]=torch.equal(s.logits(prompt),baseline_logits)
    record["restored_tokens_exact"]=s.generate(prompt,128)["token_ids"]==baseline_tokens
    record["restoration_pass"]=record["restored_state_sha256"]==PRIMARY_STATE_SHA and record["restored_logits_exact"] and record["restored_tokens_exact"] and not any(p.requires_grad for p in s.model.parameters())
    record["pass"]=record["pass"] and record["restoration_pass"]
    record["seconds"]=time.perf_counter()-start
    return record


def main():
    from .solver import Solver
    from .integrity import state_digest
    ap=argparse.ArgumentParser(); ap.add_argument("--out",type=Path,required=True); a=ap.parse_args()
    assert_committed(); hashes=source_hashes()
    a.out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter(); deadline=start+BUDGET_SECONDS
    path,training=prepare_data(a.out)
    calibration=Path("data/calibration/check_n6_compact.jsonl")
    if sha_file(calibration)!=CALIBRATION_SHA: raise RuntimeError("Calibration data changed")
    prompt=render(read_jsonl(calibration)[0],"equations","compact")
    s=Solver("smol17","cuda","bfloat16",4)
    model=stable_model(s)
    if state_digest(s.model)!=PRIMARY_STATE_SHA: raise RuntimeError("Frozen base fingerprint changed")
    baseline=s.logits(prompt); tokens=s.generate(prompt,128)["token_ids"]
    if not torch.equal(s.logits(prompt),baseline) or s.generate(prompt,128)["token_ids"]!=tokens: raise RuntimeError("Baseline unstable")
    original=next(r for r in read_jsonl(Path("results/gate0/smol17_n6_compact_check128/rows.jsonl")) if r["id"]==read_jsonl(calibration)[0]["id"])
    if original["prompt"]!=prompt or original["token_ids"]!=tokens: raise RuntimeError("Baseline differs from Gate 0 calibration")
    capacity=torch.cuda.get_device_properties(0).total_memory/2**20
    records=[]
    report={"status":"TECHNICAL PILOT ONLY; no effectiveness scores", "git_revision":git_head(),"source_sha256":hashes,
            "model":model,"baseline_matches_gate0":True,"pilot_dataset_sha256":sha_file(path),"training_ids":[p["id"] for p in training],
            "settings":{"ranks":list(RANKS),"microsteps_per_rank":MICROSTEPS,"gradient_accumulation":ACCUM,"lr":LR,"relative_frobenius_cap":RELATIVE_CAP,"training_target":"exact compact trace and final answer","budget_seconds":BUDGET_SECONDS},"gpu_capacity_mib":capacity,"ranks":records}
    def write():
        report["elapsed_seconds"]=time.perf_counter()-start
        tmp=a.out/"pilot_report.json.tmp"; tmp.write_text(json.dumps(report,indent=2,allow_nan=False)); tmp.replace(a.out/"pilot_report.json")
    # Pilot measures both candidate ranks and their total-capacity matched pooled controls.
    for rank in RANKS:
        if time.perf_counter()>deadline: break
        rec=run_rank(s,rank,training,prompt,baseline,tokens,deadline); records.append(rec); write()
        if not rec["restoration_pass"] or (not rec["pass"] and (rank in (4,24) or not rec.get("oom",False))): break
    rs={x["rank"]:x for x in records}; options={}
    for r in (4,8):
        ok=all(k in rs and rs[k]["pass"] and rs[k]["peak_reserved_mib"]<=0.9*capacity for k in (r,6*r))
        hours=(FUTURE_TRAIN_MICROSTEPS_R*rs[r]["mean_microstep_seconds"]+FUTURE_TRAIN_MICROSTEPS_6R*rs[6*r]["mean_microstep_seconds"])/3600 if ok else None
        options[str(r)]={"technical_fit":ok,"projected_training_hours":hours,"within_training_budget_with_25pct_margin":ok and hours*1.25<=FUTURE_TRAIN_HOURS}
    report["candidate_feasibility"]=options
    report["pass_rank4"]=options["4"]["within_training_budget_with_25pct_margin"] and all(x["restoration_pass"] and (x["pass"] or x.get("oom",False)) for x in records)
    report["decision"]="REVIEW rank-4 feasibility; no training authorised" if report["pass_rank4"] else "STOP AND REVIEW resource/integrity constraints"
    write(); print(json.dumps({"pass_rank4":report["pass_rank4"],"candidate_feasibility":options,"decision":report["decision"]},indent=2))
    if not report["pass_rank4"]: raise SystemExit(1)

if __name__=="__main__": main()
