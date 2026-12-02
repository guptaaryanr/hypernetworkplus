"""Bank B1: locked training data, independent bounded adapters, no scientific scoring."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import gc
import json
import math
from pathlib import Path
import random
import subprocess
import time

from .bank_b_pilot import encode, source_hashes as pilot_source_hashes
from .bank_b_lora import attach, trainables, param_count, project_all, RELATIVE_CAP
from .gate1_data import prepare, audit, enrich
from .gate1_protocol import (assert_committed, sha_file, stable_model, git_head,
                            PRIMARY_STATE_SHA, CALIBRATION_SHA)
from .gate1_store import hash_object
from .problems import DEVELOPMENT, read_jsonl, render

VERSION = 'bank-b1-v1'
SEED = 420001
INIT = 420101
ORDER = 420201
LIMITED = 420301
N = 192
EPOCHS = 2
ACCUM = 4
LR = 2e-4
CLIP = 1.0
CHECKPOINT_UPDATES = 48
BUDGET = 12 * 3600
FAMILIES = tuple(sorted(f'{t}/{r}' for t, r in DEVELOPMENT))
SPECIALISTS = tuple('specialist_' + f.replace('/', '_') for f in FAMILIES)
ARMS = ('pooled_limited', 'pooled_full', 'pooled_total_matched') + SPECIALISTS
PILOT = Path('results/gate1/bank_b/pilot/pilot_report.json')
PILOT_DATA = PILOT.with_name('pilot_data.jsonl')
CAL = Path('data/calibration/check_n6_compact.jsonl')
CAL_ROWS = Path('results/gate0/smol17_n6_compact_check128/rows.jsonl')
EXPECTED_PARAMS = {4: 1769472, 24: 10616832}


def atomic_json(path, obj):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')
    tmp.replace(path)


def committed_hashes(paths):
    for path in paths:
        subprocess.check_call(['git', 'ls-files', '--error-unmatch', str(path)], stdout=subprocess.DEVNULL)
    subprocess.check_call(['git', 'diff', 'HEAD', '--quiet', '--', *map(str, paths)])
    return {str(p): sha_file(p) for p in paths}


def current_sources():
    assert_committed()
    return {**pilot_source_hashes(), **committed_hashes([
        Path('src/hypernetwork_plus/bank_b_train.py'),
        Path('tests/test_bank_b_train.py'), Path('docs/gate1_bank_b_training.md')])}


def verify_pilot():
    p = json.loads(PILOT.read_text())
    if not p['pass_rank4'] or not p['baseline_matches_gate0'] or sha_file(PILOT_DATA) != p['pilot_dataset_sha256']:
        raise RuntimeError('Pilot did not qualify, or pilot data changed')
    if pilot_source_hashes() != p['source_sha256']:
        raise RuntimeError('Pilot source changed; review before training')
    records = {r['rank']: r for r in p['ranks']}
    for rank in (4, 24):
        r = records[rank]
        if not (r['pass'] and r['restoration_pass'] and r['restored_state_sha256'] == PRIMARY_STATE_SHA
                and r['trainable_parameters'] == EXPECTED_PARAMS[rank] and r['target_modules'] == 72
                and r['peak_reserved_mib'] <= .9 * p['gpu_capacity_mib']):
            raise RuntimeError(f'Pilot rank {rank} invalid')
    if not p['candidate_feasibility']['4']['within_training_budget_with_25pct_margin']:
        raise RuntimeError('Pilot budget exceeded')
    return p


def prior_paths(train_path=None):
    sources = sorted(set(Path('data/calibration').glob('*.jsonl')) |
                     set(Path('data/gate1').rglob('*.jsonl')) | {PILOT_DATA})
    if train_path is not None:
        sources = [p for p in sources if p.resolve() != train_path.resolve()]
    for p in (Path('data/gate1/discovery.jsonl'), Path('data/gate1/validation.jsonl'), CAL, PILOT_DATA):
        if p not in sources or not p.is_file():
            raise RuntimeError(f'Missing consumed dataset: {p}')
    return sources


def locked_schedule(problems):
    """Same union and epoch orders; restricted arms are subsequences, never oversampled."""
    counts = Counter(p['family'] for p in problems)
    if counts != Counter({f: N for f in FAMILIES}) or len({p['id'] for p in problems}) != 6*N:
        raise ValueError('Unexpected training set')
    byfam = {f: sorted(p['id'] for p in problems if p['family'] == f) for f in FAMILIES}
    small = set()
    rng = random.Random(LIMITED)
    for f in FAMILIES:
        small.update(rng.sample(byfam[f], N//6))
    union = sorted(p['id'] for p in problems)
    orders = []
    for e in range(EPOCHS):
        ids = union.copy()
        random.Random(ORDER+e).shuffle(ids)
        orders.append(ids)
    def arm(rank, keep):
        epochs = [[pid for pid in order if pid in keep] for order in orders]
        steps = sum(map(len, epochs))
        if steps % ACCUM or any(len(x) % ACCUM for x in epochs):
            raise ValueError('Nonintegral accumulation window')
        return {'rank': rank, 'epochs': epochs, 'unique_examples': len(keep),
                'microsteps': steps, 'updates': steps//ACCUM,
                'initialisation_seed': INIT, 'trainable_parameters': EXPECTED_PARAMS[rank]}
    result = {'pooled_limited': arm(4, small), 'pooled_full': arm(4, set(union)),
              'pooled_total_matched': arm(24, set(union))}
    result.update({name: arm(4, set(byfam[f])) for name, f in zip(SPECIALISTS, FAMILIES)})
    if sum(v['microsteps'] for v in result.values()) != 7296:
        raise AssertionError('Wrong total exposure')
    return result


def settings():
    return {'version': VERSION, 'seed': SEED, 'init_seed': INIT, 'order_seed': ORDER,
            'limited_seed': LIMITED, 'per_family': N, 'epochs': EPOCHS, 'accumulation': ACCUM,
            'lr': LR, 'weight_decay': 0., 'gradient_cap': CLIP, 'relative_cap': RELATIVE_CAP,
            'alpha_over_rank': 1., 'checkpoint_updates': CHECKPOINT_UPDATES,
            'active_budget_seconds': BUDGET, 'memory_fraction_limit': .9,
            'training_target': 'exact compact trace and final answer + EOS',
            'arm_order': list(ARMS)}


def assert_disjoint(report):
    for group in ('overlap_rows', 'within_duplicate_rows'):
        if any(report[group][key] for key in ('id', 'graph_key', 'expression_key')):
            raise RuntimeError('Training dataset overlaps consumed problems')


def prepare_training(out):
    pilot = verify_pilot()
    sources = current_sources()
    paths = prior_paths()
    prior = [p for f in paths for p in read_jsonl(f)]
    rows = prepare(SEED, 'bank_b_train', N, 6, 13, prior)
    report = audit(rows, prior); assert_disjoint(report)
    arms = locked_schedule(rows)
    out.mkdir(parents=True, exist_ok=False)
    data = out/'train.jsonl'
    with data.open('x') as f:
        for p in rows:
            f.write(json.dumps(p, sort_keys=True, allow_nan=False)+'\n')
    report.update(dataset_sha256=sha_file(data), seed=SEED, stage='bank_b_train',
                  excluded_files={str(f): sha_file(f) for f in paths})
    atomic_json(out/'train.audit.json', report)
    plan = {'settings': settings(), 'source_sha256': sources, 'pilot_sha256': sha_file(PILOT),
            'data_sha256': sha_file(data), 'audit_sha256': sha_file(out/'train.audit.json'),
            'excluded_files': report['excluded_files'], 'arms': arms, 'base_state_sha256': PRIMARY_STATE_SHA,
            'model': pilot['model'], 'git_revision': git_head()}
    atomic_json(out/'training_plan.json', {'plan': plan, 'plan_sha256': hash_object(plan)})
    print(json.dumps({'data': str(data), 'n': len(rows), 'overlap': report['overlap_rows'],
                      'arms': {k: {x:v for x,v in a.items() if x != 'epochs'} for k,a in arms.items()}}, indent=2))


def load_plan(folder):
    pilot = verify_pilot()
    path = folder/'training_plan.json'; data = folder/'train.jsonl'; ap = folder/'train.audit.json'
    committed_hashes([path, data, ap])
    wrapper = json.loads(path.read_text()); plan = wrapper['plan']
    if hash_object(plan) != wrapper['plan_sha256'] or plan['settings'] != settings():
        raise RuntimeError('Plan/configuration mismatch')
    if (plan['source_sha256'] != current_sources() or plan['pilot_sha256'] != sha_file(PILOT)
        or plan['model'] != pilot['model'] or plan['base_state_sha256'] != PRIMARY_STATE_SHA
        or plan['data_sha256'] != sha_file(data) or plan['audit_sha256'] != sha_file(ap)):
        raise RuntimeError('Plan provenance changed')
    expected = {str(p): sha_file(p) for p in prior_paths(data)}
    if plan['excluded_files'] != expected:
        raise RuntimeError('Previously consumed data changed or new datasets exist')
    manifest = json.loads(ap.read_text()); assert_disjoint(manifest)
    if manifest['dataset_sha256'] != plan['data_sha256'] or manifest['excluded_files'] != expected:
        raise RuntimeError('Audit provenance mismatch')
    rows = read_jsonl(data)
    for p in rows:
        if p['split'] != 'bank_b_train' or p['master_seed'] != SEED or p['modulus'] is not None or p['node_count'] != 6 or p['literal_bound'] != 13 or enrich(p) != p:
            raise RuntimeError('Training row mismatch')
    # Recompute exclusions and references; this is CPU-only.
    reaudited = audit(rows, [p for f in expected for p in read_jsonl(Path(f))]); assert_disjoint(reaudited)
    if any(manifest[k] != reaudited[k] for k in ('n','prior_n','overlap_rows','within_duplicate_rows')):
        raise RuntimeError('Audit does not reproduce')
    if plan['arms'] != locked_schedule(rows):
        raise RuntimeError('Training schedule changed')
    return plan, wrapper['plan_sha256'], rows


def adapter_tensors(adapters):
    return {f'{k}.{n}': getattr(a,n).detach().cpu().contiguous().clone()
            for k,a in adapters.items() for n in ('A','B')}


def restore_factors(adapters, tensors):
    import torch
    expect = {f'{k}.{n}': getattr(a,n) for k,a in adapters.items() for n in ('A','B')}
    if set(expect) != set(tensors):
        raise RuntimeError('Adapter keys mismatch')
    with torch.no_grad():
        for k,p in expect.items():
            v = tensors[k]
            if v.shape != p.shape or v.dtype != torch.float32 or not bool(torch.isfinite(v).all()):
                raise RuntimeError(f'Invalid adapter factor {k}')
            p.copy_(v.to(p.device))
    if any(a.relative_norm() > RELATIVE_CAP*(1+1e-6) for a in adapters.values()):
        raise RuntimeError('Loaded factor exceeds cap')


def save_checkpoint(path, key, next_step, adapters, optimizer, records, use_cuda=True):
    import torch
    tmp = path.with_name(path.name+'.tmp')
    torch.save({'key': key, 'next_step': next_step, 'factors': adapter_tensors(adapters),
                'optimizer': optimizer.state_dict(), 'records': records,
                'cpu_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state(0) if use_cuda else None}, tmp)
    tmp.replace(path)


def restore_checkpoint(path, key, adapters, optimizer, total, use_cuda=True):
    import torch
    ck = torch.load(path, map_location='cpu', weights_only=True)
    pos = ck['next_step']
    if ck['key'] != key or type(pos) is not int or not 0 <= pos <= total or pos % ACCUM or len(ck['records']) != pos//ACCUM:
        raise RuntimeError('Checkpoint provenance or boundary mismatch')
    restore_factors(adapters, ck['factors'])
    optimizer.load_state_dict(ck['optimizer'])
    if (ck['cuda_rng'] is not None) != use_cuda:
        raise RuntimeError('Checkpoint device mode differs')
    torch.set_rng_state(ck['cpu_rng'])
    if use_cuda: torch.cuda.set_rng_state(ck['cuda_rng'], 0)
    return pos, ck['records']


def baseline(s):
    import torch
    from .integrity import state_digest
    if state_digest(s.model) != PRIMARY_STATE_SHA or sha_file(CAL) != CALIBRATION_SHA:
        raise RuntimeError('Base/calibration fingerprint differs')
    p = read_jsonl(CAL)[0]; prompt = render(p,'equations','compact')
    raw = next(r for r in read_jsonl(CAL_ROWS) if r['id'] == p['id'])
    logit = s.logits(prompt); tokens = s.generate(prompt,128)['token_ids']
    if not bool(torch.isfinite(logit).all()) or raw['prompt'] != prompt or raw['token_ids'] != tokens:
        raise RuntimeError('Gate 0 baseline mismatch')
    return prompt, logit, tokens


def train_arm(plan, phash, problems, out, name, resume=False):
    import torch
    from safetensors.torch import save_file, load_file
    from .solver import Solver
    from .integrity import state_digest
    spec = plan['arms'][name]; total = spec['microsteps']; rank = spec['rank']
    path = out/name; ck = path/'checkpoint.pt'; final = path/'adapter.safetensors'; report_path=path/'report.json'
    key = hash_object({'plan':phash, 'arm':name, 'spec':spec})
    if report_path.exists() or final.exists():
        raise RuntimeError('Arm has existing final artifact; audit or review, never overwrite')
    if (path/'QUARANTINE').exists():
        raise RuntimeError('Arm quarantined; review')
    if resume:
        if not ck.is_file(): raise RuntimeError('No checkpoint to resume')
    elif path.exists():
        raise FileExistsError(path)
    # Root lock is held by caller. A stale running session is accounted through its last recorded tick.
    budget_file=out/'budget.json'
    if budget_file.exists():
        budget=json.loads(budget_file.read_text())
        if budget['plan_sha256']!=phash: raise RuntimeError('Budget plan mismatch')
        stale=[x for x in budget['sessions'] if x['status']=='running']
        if stale and (not resume or any(x['arm']!=name for x in stale)):
            raise RuntimeError('Stale session: review and explicitly resume that arm')
        for x in stale: x['status']='crash_tail_unverified'
    else:
        budget={'plan_sha256':phash,'sessions':[]}
    prior=sum(x['active_seconds'] for x in budget['sessions']); start=time.perf_counter()
    session={'arm':name,'start_utc':datetime.now(timezone.utc).isoformat(),'active_seconds':0.,'status':'running','resume':resume,'git_revision':git_head()}
    budget['sessions'].append(session)
    def tick(status=None):
        session['active_seconds']=time.perf_counter()-start
        if status is not None: session['status']=status
        atomic_json(budget_file,budget)
        return prior+session['active_seconds']
    if tick()>=BUDGET:
        tick('budget_exhausted'); raise RuntimeError('Bank B training budget exhausted')
    if not resume: path.mkdir(parents=True,exist_ok=False)
    s=None; pre=None; records=[]; status='failed'; interrupted=False; failure=None
    tmp=path/'adapter.safetensors.tmp'; peak=0.; peak_alloc=0.; checked=False
    try:
        s=Solver('smol17','cuda','bfloat16',4)
        if stable_model(s)!=plan['model']: raise RuntimeError('Model/environment differs from pilot')
        pre=baseline(s); prompt, base_logits, base_tokens=pre
        lookup={p['id']:p for p in problems}; schedule=[pid for epoch in spec['epochs'] for pid in epoch]
        capacity=torch.cuda.get_device_properties(0).total_memory/2**20
        torch.manual_seed(INIT); torch.cuda.manual_seed_all(INIT)
        with attach(s.layers,rank,seed=spec['initialisation_seed']) as adapters:
            params=trainables(adapters); param_ids={id(p) for p in params}
            if len(adapters)!=72 or param_count(adapters)!=spec['trainable_parameters'] or {id(p) for p in s.model.parameters() if p.requires_grad}!=param_ids:
                raise RuntimeError('Unexpected trainable parameter set')
            zero_logits=s.logits(prompt); zero_generation=s.generate(prompt,128)
            if not torch.equal(zero_logits,base_logits) or zero_generation['token_ids']!=base_tokens:
                raise RuntimeError('Zero adapter failed identity')
            peak=max(peak,zero_generation['cuda_peak_reserved_mib']); peak_alloc=max(peak_alloc,zero_generation['cuda_peak_allocated_mib'])
            if peak>.9*capacity: raise RuntimeError('Zero-adapter memory exceeds limit')
            optimizer=torch.optim.AdamW(params,lr=LR,weight_decay=0.,foreach=False)
            s.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            s.model.train()
            if resume:
                pos,records=restore_checkpoint(ck,key,adapters,optimizer,total)
                peak=max(peak,max((r['peak_reserved_mib'] for r in records),default=0.))
                peak_alloc=max(peak_alloc,max((r['peak_allocated_mib'] for r in records),default=0.))
            else:
                pos=0; save_checkpoint(ck,key,0,adapters,optimizer,records)
            try:
                while pos<total:
                    if tick()>=BUDGET: raise TimeoutError('Recorded active budget exhausted')
                    s.sync(); t=time.perf_counter(); torch.cuda.reset_peak_memory_stats()
                    optimizer.zero_grad(set_to_none=True); micro=[]
                    for i in range(pos,pos+ACCUM):
                        x,y,nprompt,ntarget=encode(s,lookup[schedule[i]])
                        result=s.model(input_ids=x,attention_mask=torch.ones_like(x),labels=y,use_cache=False)
                        loss=result.loss
                        if not bool(torch.isfinite(loss)): raise RuntimeError('Nonfinite loss')
                        micro.append({'id':schedule[i],'loss':float(loss.detach()),'prompt_tokens':nprompt,'target_tokens':ntarget})
                        (loss/ACCUM).backward(); del result,loss,x,y
                    if any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in params):
                        raise RuntimeError('Invalid adapter gradient')
                    if any(p.grad is not None for p in s.model.parameters() if id(p) not in param_ids):
                        raise RuntimeError('Frozen parameter received gradient')
                    grad=float(torch.nn.utils.clip_grad_norm_(params,CLIP,error_if_nonfinite=True))
                    if not math.isfinite(grad): raise RuntimeError('Nonfinite gradient norm')
                    optimizer.step(); optimizer.zero_grad(set_to_none=True)
                    proj=project_all(adapters)
                    if proj['max_relative_norm']>RELATIVE_CAP*(1+1e-6): raise RuntimeError('Norm cap violated')
                    s.sync(); mem=torch.cuda.max_memory_reserved()/2**20; alloc=torch.cuda.max_memory_allocated()/2**20
                    peak=max(peak,mem); peak_alloc=max(peak_alloc,alloc)
                    if mem>.9*capacity: raise RuntimeError('Reserved memory exceeds locked limit')
                    pos+=ACCUM
                    records.append({'update':pos//ACCUM,'microsteps':micro,'gradient_norm':grad,
                                    'projection':proj,'seconds':time.perf_counter()-t,
                                    'peak_reserved_mib':mem,'peak_allocated_mib':alloc})
                    # Persist only complete optimiser boundaries. A crash can replay at most 48 updates.
                    if pos==total or (pos//ACCUM)%CHECKPOINT_UPDATES==0 or pos%(total//EPOCHS)==0:
                        save_checkpoint(ck,key,pos,adapters,optimizer,records)
                    if (pos//ACCUM)%24==0 or pos==total:
                        print(f'{name}: {pos}/{total} microsteps; peak reserved {peak:.0f} MiB',flush=True)
                if not any(r['gradient_norm']>0 for r in records): raise RuntimeError('No nonzero gradients')
                s.model.eval(); s.model.gradient_checkpointing_disable()
                changed=s.logits(prompt)
                if not bool(torch.isfinite(changed).all()) or torch.equal(changed,base_logits):
                    raise RuntimeError('Trained adapter did not change finite logits on audit prompt')
                trained=s.generate(prompt,128)
                tensors=adapter_tensors(adapters)
                save_file(tensors,str(tmp),metadata={'plan_sha256':phash,'arm':name,'rank':str(rank)})
                reloaded=load_file(str(tmp),device='cpu')
                if set(tensors)!=set(reloaded) or any(not torch.equal(v,reloaded[k]) for k,v in tensors.items()):
                    raise RuntimeError('Adapter serialization mismatch')
                # Restore from exported factors and verify deterministic learned inference.
                restore_factors(adapters,reloaded)
                restored_logits=s.logits(prompt); reloaded_gen=s.generate(prompt,128)
                if not torch.equal(restored_logits,changed) or reloaded_gen['token_ids']!=trained['token_ids']:
                    raise RuntimeError('Reloaded adapter does not reproduce trained behaviour')
                for g in (trained,reloaded_gen):
                    peak=max(peak,g['cuda_peak_reserved_mib']); peak_alloc=max(peak_alloc,g['cuda_peak_allocated_mib'])
                if peak>.9*capacity: raise RuntimeError('Trained-adapter memory exceeds limit')
                norm=max(a.relative_norm() for a in adapters.values())
                for a in adapters.values(): a.enabled=False
                if not torch.equal(s.logits(prompt),base_logits) or s.generate(prompt,128)['token_ids']!=base_tokens:
                    raise RuntimeError('Disabled adapter failed identity')
                checked=True
            finally:
                s.model.eval(); s.model.gradient_checkpointing_disable()
                optimizer=None
        # Exit attach before hashing base tensors, which must have their original keys.
        if state_digest(s.model)!=PRIMARY_STATE_SHA or not torch.equal(s.logits(prompt),base_logits) or s.generate(prompt,128)['token_ids']!=base_tokens or any(p.requires_grad for p in s.model.parameters()):
            raise RuntimeError('Frozen backbone restoration failed')
        if not checked: raise RuntimeError('Trained adapter verification incomplete')
        # Report full exposure and every update; no accuracy or loss-based selection.
        if [x['id'] for r in records for x in r['microsteps']]!=schedule: raise RuntimeError('Training exposure mismatch')
        final_sha=sha_file(tmp)
        report={'status':'COMPLETE; trained adapter, no scientific scoring','arm':name,'rank':rank,
                'plan_sha256':phash,'arm_key':key,'adapter_sha256':final_sha,'trainable_parameters':spec['trainable_parameters'],
                'unique_examples':spec['unique_examples'],'microsteps':len(schedule),'updates':len(records),
                'prompt_tokens':sum(m['prompt_tokens'] for r in records for m in r['microsteps']),
                'target_tokens':sum(m['target_tokens'] for r in records for m in r['microsteps']),
                'peak_reserved_mib':peak,'peak_allocated_mib':peak_alloc,'gpu_capacity_mib':capacity,
                'max_relative_norm':norm,'max_observed_relative_norm':max(r['projection']['max_relative_norm'] for r in records),
                'base_state_sha256':PRIMARY_STATE_SHA,'restoration_pass':True,'reload_pass':True,
                'max_logit_change':float((changed-base_logits).abs().max()),
                'training_update_seconds':sum(r['seconds'] for r in records),'records':records}
        tmp.replace(final); atomic_json(report_path,report); status='complete'
        # Final factors are portable; optimizer checkpoint is not needed after completion.
        ck.unlink(missing_ok=True)
    except KeyboardInterrupt:
        interrupted=True; failure='KeyboardInterrupt'; status='interrupted'
    except Exception as exc:
        failure=f'{type(exc).__name__}: {exc}'; status='failed'
    finally:
        if status!='complete':
            restored=False
            try:
                if s is not None and pre is not None:
                    s.model.eval(); s.model.gradient_checkpointing_disable(); gc.collect(); torch.cuda.empty_cache()
                    restored=(state_digest(s.model)==PRIMARY_STATE_SHA and torch.equal(s.logits(pre[0]),pre[1])
                              and s.generate(pre[0],128)['token_ids']==pre[2] and not any(p.requires_grad for p in s.model.parameters()))
            except Exception:
                restored=False
            if not restored and s is not None: (path/'QUARANTINE').write_text('Base restoration could not be verified; review before further training.\n')
            atomic_json(path/'last_failure.json',{'status':status,'error':failure,'restoration_pass':restored,'checkpoint_exists':ck.exists()})
            # Non-interruption failures require explicit investigation, not an automatic retry.
            if not interrupted: (path/'QUARANTINE').write_text('Training failure; review last_failure.json.\n')
        tick(status)
    if status!='complete': raise RuntimeError(f'{name}: {status}: {failure}; review retained checkpoint/report')
    print(f'{name} complete; no scientific scores produced',flush=True)


def audit_training(plan, phash, out):
    from safetensors.torch import load_file
    import torch
    result={}; total=0; exposures={}
    for name in ARMS:
        path=out/name; report=json.loads((path/'report.json').read_text()); spec=plan['arms'][name]
        if (path/'QUARANTINE').exists() or report['plan_sha256']!=phash or report['arm']!=name or report['rank']!=spec['rank'] or report['adapter_sha256']!=sha_file(path/'adapter.safetensors'):
            raise RuntimeError(f'Invalid artifact: {name}')
        expected=[pid for e in spec['epochs'] for pid in e]
        rows=report['records']; actual=[r['id'] for upd in rows for r in upd['microsteps']]
        if actual!=expected or report['microsteps']!=spec['microsteps'] or len(rows)!=spec['updates'] or report['updates']!=spec['updates'] or not report['restoration_pass'] or not report['reload_pass'] or report['base_state_sha256']!=PRIMARY_STATE_SHA:
            raise RuntimeError(f'Exposure/integrity mismatch: {name}')
        if (report['max_observed_relative_norm']>RELATIVE_CAP*(1+1e-6) or report['peak_reserved_mib']>.9*report['gpu_capacity_mib'] or any(upd['projection']['max_relative_norm']>RELATIVE_CAP*(1+1e-6) for upd in rows)):
            raise RuntimeError(f'Norm/memory limit exceeded: {name}')
        t=load_file(str(path/'adapter.safetensors'),device='cpu')
        if len(t)!=144 or sum(v.numel() for v in t.values())!=spec['trainable_parameters'] or any(v.dtype!=torch.float32 or not bool(torch.isfinite(v).all()) for v in t.values()):
            raise RuntimeError(f'Invalid adapter factors: {name}')
        total+=len(actual); exposures[name]=Counter(actual)
        result[name]={k:v for k,v in report.items() if k!='records'}
        result[name]['artifact_bytes']=(path/'adapter.safetensors').stat().st_size
    pooled=exposures['pooled_full']; specialists=sum((exposures[a] for a in SPECIALISTS),Counter())
    if pooled!=specialists or pooled!=exposures['pooled_total_matched'] or total!=7296:
        raise RuntimeError('Matched exposure failed')
    for key in ('prompt_tokens','target_tokens'):
        if result['pooled_full'][key]!=sum(result[a][key] for a in SPECIALISTS) or result['pooled_full'][key]!=result['pooled_total_matched'][key]:
            raise RuntimeError('Token exposure mismatch')
    budget=json.loads((out/'budget.json').read_text())
    if budget['plan_sha256']!=phash or any(s['status']=='running' for s in budget['sessions']): raise RuntimeError('Training budget ledger mismatch')
    active=sum(s['active_seconds'] for s in budget['sessions'])
    if active>BUDGET: raise RuntimeError('Recorded budget exceeded; review')
    report={'status':'B1 complete; no scientific effectiveness established','plan_sha256':phash,'arms':result,
            'total_microsteps':total,'total_updates':total//ACCUM,'recorded_active_seconds':active,
            'same_pooled_and_specialist_exposure':True,'same_token_exposure':True,
            'crash_tail_unverified':any(s['status']=='crash_tail_unverified' for s in budget['sessions']),
            'budget_sha256':sha_file(out/'budget.json')}
    path=out/'training_summary.json'
    if path.exists(): raise FileExistsError(path)
    atomic_json(path,report)
    print(json.dumps({k:v for k,v in report.items() if k!='arms'},indent=2))


def main():
    ap=argparse.ArgumentParser(); sub=ap.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare'); p.add_argument('--out',type=Path,required=True)
    t=sub.add_parser('train'); t.add_argument('--data',type=Path,required=True); t.add_argument('--out',type=Path,required=True); t.add_argument('--arm',choices=ARMS,required=True); t.add_argument('--resume',action='store_true')
    a=sub.add_parser('audit'); a.add_argument('--data',type=Path,required=True); a.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    if args.command=='prepare': prepare_training(args.out); return
    plan,phash,rows=load_plan(args.data)
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/'training.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.command=='train':
            if (args.out/'training_summary.json').exists(): raise RuntimeError('Training bank already complete')
            # Enforce fixed arm order; no stopping/reordering based on learning losses.
            i=ARMS.index(args.arm)
            for name in ARMS[:i]:
                if not (args.out/name/'report.json').is_file(): raise RuntimeError(f'Prior arm not complete: {name}')
            train_arm(plan,phash,rows,args.out,args.arm,args.resume)
        else: audit_training(plan,phash,args.out)

if __name__=='__main__': main()
