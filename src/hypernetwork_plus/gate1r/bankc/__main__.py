"""Bank C preparation, baseline selection, technical preflight and bounded discovery."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import re
import time

from .. import calibration as old
from ..recalibration import protocol as repair
from . import protocol as p
from . import hooks

DATA=Path('data/gate1r/bankc_v1')
RESULTS=Path('results/gate1r/bankc_v1')
REPAIR_DATA=Path('data/gate1r/calibration_repair_v2')
REPAIR_REPORT=Path('results/gate1r/calibration_repair_v2/comparison_run1.json')
V1_MANIFEST=old.DATA/'manifest.json'
LOCK_HASH='8a18c6ffa2e82e8cc9fc1bbe480fb4e19d03de948c807ff7f9c34c272b0c18d5'
REPAIR_MANIFEST_HASH='391378af30ff1315223899c660db9d10faceb4aeb584a560253fd4aa0bbd6d86'
TAG='d728a83ca0bcc0f95837c5e2e8bc0f3894b64100'
DOC=Path('docs/gate1r_bankc_protocol.md')


def read_json(path): return json.loads(Path(path).read_text())

def hash_obj(x): return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def source_hash():
    root=Path('src/hypernetwork_plus')
    paths=[root/n for n in ('problems.py','scoring.py','solver.py','integrity.py','bank.py','interventions.py','gate1_data.py','gate1_store.py')]
    paths+=sorted((root/'gate1r').glob('*.py'))+sorted((root/'gate1r/recalibration').glob('*.py'))+sorted((root/'gate1r/bankc').glob('*.py'))+[DOC,old.CFG]
    return hash_obj({str(f):old.digest(f) for f in paths})


def historical_files():
    """Explicit prior consumed splits only; no holdout discovery or inspection."""
    m=read_json(V1_MANIFEST)
    if old.digest(old.LOCK)!=LOCK_HASH or old.digest(REPAIR_DATA/'manifest.json')!=REPAIR_MANIFEST_HASH:
        raise RuntimeError('Unexpected model lock or v2 manifest')
    if read_json(REPAIR_REPORT)['manifest_sha256']!=REPAIR_MANIFEST_HASH:
        raise RuntimeError('Unexpected v2 report')
    if old.git('rev-parse','gate1-ab-frozen^{commit}')!=TAG:
        raise RuntimeError('Historical tag differs from reviewed snapshot')
    out={**m['historical_exclusion_files'],str(old.DATA/'problems.jsonl'):m['dataset_sha256'],
         str(REPAIR_DATA/'problems.jsonl'):read_json(REPAIR_DATA/'manifest.json')['dataset_sha256']}
    for path,digest in out.items():
        if old.digest(path)!=digest: raise RuntimeError(f'Historical dataset changed: {path}')
    return out


def prepare():
    from ...gate1_data import enrich
    from ...problems import generate
    if DATA.exists(): raise FileExistsError(DATA)
    files=historical_files()
    known_ids=set(); prior=[]; opaque=0; n_records=0
    for path in sorted(files):
        for r in old.read_rows(path):
            n_records+=1
            if not isinstance(r,dict): raise ValueError(f'Unexpected row in {path}')
            for k in ('id','problem_id'):
                if isinstance(r.get(k),str): known_ids.add(r[k])
            if r.get('kind')=='science': continue
            x=r if 'nodes' in r else r.get('problem')
            if isinstance(x,dict) and 'nodes' in x and 'output' in x:
                if x.get('id') is None: raise RuntimeError(f'Unidentified DAG in {path}')
                known_ids.add(x['id']); prior.append(enrich(x))
            else:
                # Some training records may contain rendered text and a stable problem ID only.
                if not any(isinstance(r.get(k),str) for k in ('id','problem_id')):
                    raise RuntimeError(f'Cannot exclude unidentified record from {path}')
                opaque+=1
    if len(known_ids)<1000 or not prior: raise RuntimeError('Historical exclusions missing')
    initial_ids=len(known_ids)
    seen={k:{r[k] for r in prior} for k in ('graph_key','expression_key','template_key')}
    manifests={}; sets={}
    for stage,seeds in (('calibration',p.CAL_SEEDS),('discovery',p.DISC_SEEDS)):
        for level in p.LEVELS:
            target={f:p.PER_FAMILY for f in p.FAMILIES}; selected=[]; template_overlap=0
            for off in range(1000):
                if not any(target.values()): break
                candidates=generate(seeds[level]+off,level,13,max(target.values()),f'bankc_{stage}',known_ids,arithmetic='integer')
                for x in candidates:
                    if not target[x['family']]: continue
                    x=enrich(x)
                    if x['id'] in known_ids or any(x[k] in seen[k] for k in ('graph_key','expression_key')): continue
                    template_overlap+=int(x['template_key'] in seen['template_key'])
                    known_ids.add(x['id'])
                    for k in seen: seen[k].add(x[k])
                    x.update(kind='arithmetic',master_seed=seeds[level]);selected.append(x);target[x['family']]-=1
            if any(target.values()): raise RuntimeError(f'Could not fill balanced split: {target}')
            import random
            random.Random(seeds[level]^0xB4C).shuffle(selected)
            name=f'{stage}_n{level}.jsonl';sets[name]=selected
            manifests[name]={'n':len(selected),'family_counts':dict(Counter(x['family'] for x in selected)),
                             'seed':seeds[level],'nodes':level,'template_repeat_or_prior_overlap':template_overlap,
                             'id_graph_expression_overlap':0}
    DATA.mkdir(parents=True,exist_ok=False)
    for name,rows in sets.items():
        old.write_rows(DATA/name,rows);manifests[name]['sha256']=old.digest(DATA/name)
    old.write_json(DATA/'bank.json',p.bank())
    old.write_json(DATA/'manifest.json',dict(stage='bankc_v1',source_sha256=source_hash(),lock_sha256=LOCK_HASH,
                   prior_files=files,prior_records=n_records,prior_unique_ids=initial_ids,prior_dag_records=len(prior),opaque_prior_records=opaque,
                   repair_report_sha256=old.digest(REPAIR_REPORT),bank_sha256=old.digest(DATA/'bank.json'),datasets=manifests,
                   limitations='Exact IDs for all prior identified records, canonical graph/expression exclusions for available DAGs only. Templates may recur; not general algebraic equivalence. No holdouts accessed.'))
    print('Frozen 144 calibration + 144 prospective discovery problems (one 72-case discovery split will be used).')
    print(json.dumps(manifests,indent=2))


def verify():
    m=read_json(DATA/'manifest.json')
    if m['source_sha256']!=source_hash() or m['lock_sha256']!=old.digest(old.LOCK) or m['prior_files']!=historical_files() or m['repair_report_sha256']!=old.digest(REPAIR_REPORT):
        raise RuntimeError('Frozen source, prior data, or model lock changed')
    if m['bank_sha256']!=old.digest(DATA/'bank.json') or read_json(DATA/'bank.json')!=p.bank(): raise RuntimeError('Bank changed')
    for name,record in m['datasets'].items():
        if old.digest(DATA/name)!=record['sha256']: raise RuntimeError(f'Dataset changed: {name}')
    if old.git('status','--porcelain','--','src','configs',str(DATA),str(DOC)):
        raise RuntimeError('Commit the frozen source, protocol, configuration and data before execution')
    return m


def dataset(stage,n):
    name=f'{stage}_n{n}.jsonl'; rows=old.read_rows(DATA/name)
    if len(rows)!=p.PER_FAMILY*len(p.FAMILIES) or len({r['id'] for r in rows})!=len(rows) or Counter(r['family'] for r in rows)!=Counter({f:p.PER_FAMILY for f in p.FAMILIES}): raise RuntimeError('Dataset roster mismatch')
    return rows


def prompt(x):
    from ...problems import render
    return render(x,'equations','work')


def load(alias):
    from ..solver import ScientificSolver
    s=ScientificSolver(alias,old.LOCK); orig=s.eos
    s.eos=repair.eos_ids(orig,s.model.config.model_type,s.tokenizer)
    return s,orig


def metadata(s,orig):
    info=s.metadata();info.pop('load_seconds_including_possible_download',None)
    return {**info,'original_eos':orig}


def calibration_path(alias,n,attempt): return RESULTS/'calibration'/alias/f'n{n}'/attempt

def discovery_path(alias,n,attempt): return RESULTS/'discovery'/alias/f'n{n}'/attempt

def selection_path(attempt): return RESULTS/f'calibration_decision_{attempt}.json'

def preflight_path(attempt): return RESULTS/f'preflight_{attempt}.json'


def current_selection(attempt):
    path=selection_path(attempt); r=read_json(path)
    if r['manifest_sha256']!=old.digest(DATA/'manifest.json') or r['decision']!=p.select(r['entries']): raise RuntimeError('Invalid selection report')
    for alias in p.ALIASES:
        for n in p.LEVELS:
            saved=r['entries'][alias][str(n)]
            cases,rows,_,out=completed('calibration',alias,n,attempt)
            recomputed=p.eligibility(rows,cases)
            recomputed.update(complete_sha256=old.digest(out/'complete.json'),run_sha256=old.digest(out/'run.json'))
            if saved!=recomputed: raise RuntimeError('Calibration report no longer bound to completed runs')
    return r


def state_digest(s):
    from ...integrity import state_digest as h
    return h(s.model)


def require_committed(paths):
    for path in paths:
        old.git('ls-files','--error-unmatch',str(path))
    if old.git('status','--porcelain','--',*[str(path) for path in paths]):
        raise RuntimeError('Commit the preceding completed results before proceeding')


def technical_preflight(attempt):
    import torch
    from ...bank import apply_intervention as old_apply, intervention_bank
    verify(); sel=current_selection(attempt)['decision']
    require_committed([selection_path(attempt),RESULTS/'calibration'])
    if sel['status']!='eligible': raise RuntimeError('No viable baseline; stop campaign')
    out=preflight_path(attempt)
    if out.exists(): raise FileExistsError(out)
    s,orig=load(sel['primary']); case=dataset('calibration',sel['nodes'])[0]; text=prompt(case)
    before=state_digest(s)
    cal=read_json(calibration_path(sel['primary'],sel['nodes'],attempt)/'run.json')
    if cal['model']!=metadata(s,orig) or cal['state_sha256']!=before: raise RuntimeError('Preflight model/environment differs from selected calibration')
    base=s.logits(text); base_tokens=s.generate(text,p.TOKENS)['token_ids']
    def finite(t): return bool(torch.isfinite(t).all())
    identity=p.bank()[0]
    with hooks.apply(s,identity,audit=True,identity_hooks=True) as ids:
        identity_logits=s.logits(text)
    id_logits=bool(torch.equal(base,identity_logits)) and hooks.check_counts(ids,identity,len(s.layers),True) and all(d['max_change']==0 for d in ids.values())
    with hooks.apply(s,identity,identity_hooks=True) as ids_gen:
        identity_tokens=s.generate(text,p.TOKENS)['token_ids']
    id_tokens=(base_tokens==identity_tokens and hooks.check_counts(ids_gen,identity,len(s.layers),True))
    legacy={a['id']:a for a in intervention_bank()};checks=[]
    for a in p.bank():
        with hooks.apply(s,a,audit=True) as stats:
            changed=s.logits(text)
        logit_counts=hooks.check_counts(stats,a,len(s.layers))
        branch_changed=all(d['max_change']>0 for d in stats.values())
        with hooks.apply(s,a) as observed:
            y=s.generate(text,p.TOKENS)
        counts=hooks.check_counts(observed,a,len(s.layers))
        restored=s.logits(text)
        legacy_equal=True
        if a['group']=='A':
            with old_apply(s,legacy[a['id']],audit=False): old_logits=s.logits(text)
            legacy_equal=bool(torch.equal(changed,old_logits))
        audited_generation_equal=True
        if a['id'] in ('C_pair_0_1_m','C_dense_0_m'):
            with hooks.apply(s,a,audit=True) as gs: audited=s.generate(text,p.TOKENS)
            audited_generation_equal=audited['token_ids']==y['token_ids'] and hooks.check_counts(gs,a,len(s.layers))
        changed_expected=bool(torch.equal(base,changed)) if a['id']=='null' else not bool(torch.equal(base,changed))
        ok=all((finite(base),finite(changed),finite(restored),logit_counts,branch_changed,counts,torch.equal(base,restored),legacy_equal,audited_generation_equal,changed_expected))
        checks.append(dict(id=a['id'],pass_=bool(ok),logit_counts=stats,generation_counts=observed,
                           legacy_logits_equal=legacy_equal,audited_generation_equal=audited_generation_equal,
                           logit_change=float((changed-base).abs().max()),seconds=y['seconds'],generated_tokens=y['generated_tokens'],peak_reserved_mib=y.get('cuda_peak_reserved_mib',0)))
        print(f"{a['id']}: {'PASS' if ok else 'FAIL'}",flush=True)
    repeat=s.generate(text,p.TOKENS)['token_ids']; after=state_digest(s)
    projection=sum(r['seconds'] for r in checks)*p.PER_FAMILY*len(p.FAMILIES)*1.2/3600
    passed=id_logits and id_tokens and base_tokens==repeat and before==after and all(c['pass_'] for c in checks) and projection<=p.HOURS['discovery'] and max(c['peak_reserved_mib'] for c in checks)<=7000
    old.write_json(out,dict(pass_=passed,technical_only=True,manifest_sha256=old.digest(DATA/'manifest.json'),selection_sha256=old.digest(selection_path(attempt)),source_sha256=source_hash(),model=metadata(s,orig),state_sha256=before,state_unchanged=before==after,identity_logits=id_logits,identity_tokens=id_tokens,restored_tokens=base_tokens==repeat,checks=checks,projected_discovery_hours_with_20pct_margin=projection,budget_hours=p.HOURS['discovery']))
    print(f'Preflight {"PASS" if passed else "FAIL"}; discovery projection {projection:.2f} hours (small technical sample, +20% margin).')
    if not passed: raise SystemExit(1)


def export(ledger, problems, actions, out, config):
    from ...gate1_store import matrix
    ledger.require_complete();rows=ledger.rows();values=matrix(rows,problems,actions)
    def atomic_text(name,text):
        path=out/name;tmp=out/(name+'.tmp');tmp.write_text(text);tmp.replace(path)
    atomic_text('rows.jsonl',''.join(json.dumps(r,sort_keys=True,allow_nan=False)+'\n' for r in rows))
    for name,response in [('correctness_matrix.csv',False),('response_matrix.csv',True)]:
        tmp=out/(name+'.tmp')
        with tmp.open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['id','family',*[a['id'] for a in actions]])
            for x,row in zip(problems,values): w.writerow([x['id'],x['family'],*([v-row[0] for v in row] if response else row)])
        tmp.replace(out/name)
    complete=dict(complete=True,n=len(rows),n_problems=len(problems),n_actions=len(actions),config_sha256=hash_obj(config),
                  files={name:old.digest(out/name) for name in ('rows.jsonl','correctness_matrix.csv','response_matrix.csv','run.json')},recorded_active_hours=ledger.active_spent()/3600)
    old.write_json(out/'complete.json',complete)


def run_stage(stage,alias,n,attempt,resume,max_calls):
    verify();problems=dataset(stage,n);actions=p.bank() if stage=='discovery' else p.bank()[:1]
    from ...gate1_store import Ledger,schedule
    pre=None
    if stage=='discovery':
        selection=current_selection(attempt)['decision'];pre=read_json(preflight_path(attempt))
        require_committed([selection_path(attempt),RESULTS/'calibration',preflight_path(attempt)])
        if selection['status']!='eligible' or (alias,n)!=(selection['primary'],selection['nodes']): raise RuntimeError('Not the selected primary configuration')
        if not pre['pass_'] or pre['manifest_sha256']!=old.digest(DATA/'manifest.json') or pre['selection_sha256']!=old.digest(selection_path(attempt)) or pre['source_sha256']!=source_hash() or [c['id'] for c in pre['checks']]!=[a['id'] for a in actions] or not all(c['pass_'] for c in pre['checks']): raise RuntimeError('Missing compatible passing preflight')
    out=calibration_path(alias,n,attempt) if stage=='calibration' else discovery_path(alias,n,attempt)
    if (out/'complete.json').exists() or (out/'QUARANTINE').exists(): raise RuntimeError('Completed or quarantined run: do not overwrite')
    out.mkdir(parents=True,exist_ok=resume)
    with (out/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        start=time.monotonic();s,orig=load(alias);before=state_digest(s);meta=metadata(s,orig)
        if pre and (pre['model']!=meta or pre['state_sha256']!=before): raise RuntimeError('Model/environment differs from preflight')
        plan=schedule(problems,actions,p.ORDER_SEED+n+(0 if stage=='calibration' else 1000))
        config=dict(stage=stage,alias=alias,nodes=n,model=meta,state_sha256=before,manifest_sha256=old.digest(DATA/'manifest.json'),source_sha256=source_hash(),dataset_sha256=old.digest(DATA/f'{stage}_n{n}.jsonl'),actions=actions,plan_sha256=hash_obj(plan),tokens=p.TOKENS,hours=p.HOURS[stage],attempt=attempt,preflight_sha256=old.digest(preflight_path(attempt)) if pre else None)
        ledger=Ledger(out/'ledger.sqlite3',config,plan,resume=resume)
        prior_active=ledger.active_spent();session=None;status='interrupted_or_failed'
        try:
            baseline_prompt=prompt(dataset('calibration',n)[0]);baseline_logits=s.logits(baseline_prompt)
            session=ledger.add_session(datetime.now(timezone.utc).isoformat(),{'git_revision':old.git('rev-parse','HEAD'),'load_seconds':s.load_seconds},time.monotonic()-start)
            runfile=out/'run.json'
            if runfile.exists():
                if read_json(runfile)!=config: raise RuntimeError('Run metadata differs')
            else: old.write_json(runfile,config)
            by_id={x['id']:x for x in problems};by_action={a['id']:a for a in actions};new=0
            for ordinal in ledger.pending():
                if prior_active+time.monotonic()-start>=p.HOURS[stage]*3600 or (max_calls is not None and new>=max_calls): break
                pid,aid=plan[ordinal];x,a=by_id[pid],by_action[aid];q=prompt(x);begin=time.monotonic()
                with hooks.apply(s,a) as obs: y=s.generate(q,p.TOKENS)
                if not hooks.check_counts(obs,a,len(s.layers)):
                    (out/'QUARANTINE').write_text('Unexpected hook execution\n');raise RuntimeError('Invalid hook execution')
                val,reason=repair.parse(y['text'],'arithmetic')
                from ...scoring import parse as strict_parse
                strict,_=strict_parse(y['text'],None)
                row=dict(ordinal=ordinal,session=session,id=pid,intervention_id=aid,intervention=a,family=x['family'],prompt=q,answer=x['answer'],prediction=None if val is None else str(val),parse_status=reason,valid=val is not None,correct=val==Fraction(x['answer']),strict_correct=strict==x['answer'],hook_stats=obs,**y)
                elapsed=time.monotonic()-begin;row['episode_seconds']=elapsed
                ledger.record(ordinal,row,elapsed,session,time.monotonic()-start);new+=1
                if len(ledger.completed)%24==0 or len(ledger.completed)==len(plan): print(f'{stage} {alias} n{n}: {len(ledger.completed)}/{len(plan)} cells',flush=True)
            import torch
            if state_digest(s)!=before or not torch.equal(baseline_logits,s.logits(baseline_prompt)):
                (out/'QUARANTINE').write_text('Persistent model state or null logits changed\n');raise RuntimeError('Model restoration failed')
            if len(ledger.completed)==len(plan):
                ledger.finish_session(session,time.monotonic()-start,'state_verified')
                export(ledger,problems,actions,out,config);status='complete_state_verified';print('Complete and exported.')
            else:
                status='checkpoint_state_verified';print(f'Checkpoint {len(ledger.completed)}/{len(plan)}; do not inspect partial accuracy.')
        finally:
            if session is not None: ledger.finish_session(session,time.monotonic()-start,status)
            ledger.close()


def completed(stage,alias,n,attempt):
    from ...gate1_store import matrix
    out=calibration_path(alias,n,attempt) if stage=='calibration' else discovery_path(alias,n,attempt)
    if (out/'QUARANTINE').exists(): raise RuntimeError('Quarantined run')
    cfg=read_json(out/'run.json');c=read_json(out/'complete.json');rows=old.read_rows(out/'rows.jsonl');problems=dataset(stage,n)
    if not c['complete'] or c['n']!=len(rows) or c['config_sha256']!=hash_obj(cfg) or cfg['stage']!=stage or cfg['alias']!=alias or cfg['nodes']!=n or cfg['source_sha256']!=source_hash() or cfg['manifest_sha256']!=old.digest(DATA/'manifest.json') or cfg['tokens']!=p.TOKENS or cfg['attempt']!=attempt or cfg['dataset_sha256']!=old.digest(DATA/f'{stage}_n{n}.jsonl') or any(old.digest(out/name)!=h for name,h in c['files'].items()): raise RuntimeError(f'Incompatible completed run {out}')
    expected=p.bank() if stage=='discovery' else p.bank()[:1]
    if cfg['actions']!=expected: raise RuntimeError('Unexpected intervention bank')
    locked=read_json(old.LOCK)[alias]
    if any(cfg['model'][k]!=v for k,v in locked.items()): raise RuntimeError('Unexpected model revision')
    if c['n_problems']!=len(problems) or c['n_actions']!=len(expected) or set(c['files'])!={'rows.jsonl','correctness_matrix.csv','response_matrix.csv','run.json'}: raise RuntimeError('Incomplete export manifest')
    matrix(rows,problems,expected)
    lookup={x['id']:x for x in problems};actions={a['id']:a for a in expected}
    for r in rows:
        x=lookup[r['id']];a=actions[r['intervention_id']];val,why=repair.parse(r['text'],'arithmetic')
        if r['prompt']!=prompt(x) or r['family']!=x['family'] or r['answer']!=x['answer'] or r['valid']!=(val is not None) or r['correct']!=(val==Fraction(x['answer'])) or r['parse_status']!=why or r['intervention']!=a or not hooks.check_counts(r['hook_stats'],a,cfg['model']['layers']): raise RuntimeError('Stored row inconsistent')
    return problems,rows,cfg,out


def calibration_report(attempt):
    verify();entries={};settings={}
    for alias in p.ALIASES:
        entries[alias]={}
        for n in p.LEVELS:
            cases,rows,cfg,out=completed('calibration',alias,n,attempt)
            m=cfg['model'];shared={k:m[k] for k in ('device','device_name','dtype','python','torch','transformers','cuda_runtime','threads','batch_size','attention','deterministic_algorithms','platform')}
            if settings and shared!=settings: raise RuntimeError('Calibration runs used different execution settings')
            settings=shared
            if n==6: first=cfg['model'],cfg['state_sha256']
            elif first!=(cfg['model'],cfg['state_sha256']): raise RuntimeError('Model state changed between calibration levels')
            e=p.eligibility(rows,cases);e.update(complete_sha256=old.digest(out/'complete.json'),run_sha256=old.digest(out/'run.json'));entries[alias][str(n)]=e
            print(f"{alias:15} n={n} acc={e['metrics']['accuracy']:.1%} valid={e['metrics']['valid_rate']:.1%} eligible={e['eligible']}")
    decision=p.select(entries)
    old.write_json(selection_path(attempt),dict(stage='baseline_only',manifest_sha256=old.digest(DATA/'manifest.json'),entries=entries,decision=decision))
    print(json.dumps(decision,indent=2))


def discovery_report(attempt):
    verify();selection=current_selection(attempt)['decision']
    if selection['status']!='eligible': raise RuntimeError('No selected configuration')
    cases,rows,cfg,out=completed('discovery',selection['primary'],selection['nodes'],attempt)
    if cfg['preflight_sha256']!=old.digest(preflight_path(attempt)): raise RuntimeError('Preflight changed')
    result=p.analyze(cases,rows,cfg['actions']);result.update(model=selection['primary'],nodes=selection['nodes'],complete_sha256=old.digest(out/'complete.json'),selection_sha256=old.digest(selection_path(attempt)))
    old.write_json(out/'analysis.json',result)
    print(json.dumps({k:{j:v[j] for j in ('static_hindsight','family_hindsight','instance_oracle_hindsight','oof_static_accuracy','oof_family_accuracy','oof_gain')} for k,v in result['comparison'].items()},indent=2))
    print(json.dumps(result['screen'],indent=2));print(f"Advance to independent validation: {result['advance_to_independent_validation']}")


def main():
    a=argparse.ArgumentParser(description=__doc__);sub=a.add_subparsers(dest='command',required=True)
    sub.add_parser('prepare')
    q=sub.add_parser('calibrate');q.add_argument('--model',choices=p.ALIASES,required=True);q.add_argument('--nodes',type=int,choices=p.LEVELS,required=True)
    for name in ('calibration-report','preflight','discover','discovery-report'):sub.add_parser(name)
    for name in ('calibrate','calibration-report','preflight','discover','discovery-report'):
        q=sub.choices[name];q.add_argument('--attempt',default='run1')
        if name in ('calibrate','discover'):q.add_argument('--resume',action='store_true');q.add_argument('--max-new-calls',type=int)
    args=a.parse_args();old.guard()
    if hasattr(args,'attempt') and not re.fullmatch(r'[A-Za-z0-9_-]{1,40}',args.attempt):a.error('Invalid attempt')
    if getattr(args,'max_new_calls',None) is not None and args.max_new_calls<1:a.error('Positive max-new-calls required')
    if args.command=='prepare':prepare()
    elif args.command=='calibrate':run_stage('calibration',args.model,args.nodes,args.attempt,args.resume,args.max_new_calls)
    elif args.command=='calibration-report':calibration_report(args.attempt)
    elif args.command=='preflight':technical_preflight(args.attempt)
    elif args.command=='discover':
        verify();s=current_selection(args.attempt)['decision']
        if s['status']!='eligible':raise RuntimeError('No eligible backbone; stop')
        run_stage('discovery',s['primary'],s['nodes'],args.attempt,args.resume,args.max_new_calls)
    else:discovery_report(args.attempt)

if __name__=='__main__':main()
