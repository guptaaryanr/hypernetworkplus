"""Bounded prompt-only observability diagnostic on the two consumed Bank A splits.
No new autoregressive generations. All extraction operates on prompt strings only.
Run from gate1r repo root. Uses the legacy solver, bank and transactional ledger.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import time
import numpy as np

import gate1_consolidated_audit as audit

OUT = Path('results/gate1r/observability_v1')
DOC = Path('docs/gate1_observability_protocol.md')
AUDIT = Path('results/gate1r/consolidated_audit_v1/report.json')
LEGACY_RIDGE = Path('results/gate1/smol17_structural_refinement.json')
SCRIPT = Path('scripts/gate1_observability.py')
OLD_SCRIPT = Path('scripts/gate1_consolidated_audit.py')
TAG = 'd728a83ca0bcc0f95837c5e2e8bc0f3894b64100'
STATE = '2b7751c9a66a076eb438daf22b4ef82b2320e7d2e6cec493d0fabeb3aa9ddac4'
EXPECTED = { 'A-discovery':'35b531763ad88d5aa6835fe47576b44c31d8ccc1bd82c3a8667703b722bf9896',
             'A-validation':'47411e46e3f75b76526b17c0131a11a199cc084dd0e872752daddebe9d59a992' }
PROBES = tuple(f'{r}_{t}_1.10' for r in ('early','middle','late') for t in ('attention','mlp'))
DEPTHS = (8,16,24)
PROJECTION_SEED = 620001
PROJECTION_DIM = 16
HOURS = 2.0
RIDGE = 0.02
BLOCKS = {
    'prompt': ('input','embedding'),
    'confidence': ('input','embedding','confidence'),
    'hidden': ('input','embedding','confidence','hidden'),
    'magnitude': ('input','embedding','confidence','hidden','magnitude'),
    'fingerprint': ('input','embedding','confidence','hidden','magnitude','pattern'),
    'shuffled_fingerprint': ('input','embedding','confidence','hidden','magnitude','shuffled_pattern'),
}


def canonical(o): return json.dumps(o, sort_keys=True, separators=(',',':'), allow_nan=False)
def hash_obj(o): return hashlib.sha256(canonical(o).encode()).hexdigest()
def read(path): return json.loads(Path(path).read_text())
def write(path,o):
    with Path(path).open('x') as f: json.dump(o,f,indent=2,sort_keys=True,allow_nan=False); f.write('\n')
def git(*args): return subprocess.check_output(['git',*args],text=True).strip()


def guard():
    if git('rev-parse','--show-toplevel') != str(Path.cwd().resolve()) or git('branch','--show-current') != 'gate1r':
        raise RuntimeError('Run from the gate1r worktree root')
    if git('rev-parse','gate1-ab-frozen^{commit}') != TAG:
        raise RuntimeError('Historical tag differs')


def committed(paths):
    for p in paths: git('ls-files','--error-unmatch',str(p))
    if git('status','--porcelain','--',*map(str,paths)):
        raise RuntimeError('Commit protocol/source/input records before running')


def inputs():
    """Verify exact archived inputs, metadata and labels' provenance. Observer gets only text."""
    from hypernetwork_plus.problems import render
    from hypernetwork_plus.bank import intervention_bank
    from hypernetwork_plus.gate1_store import hash_object
    historical=read(AUDIT)
    if historical['unique_problems']!=648 or historical['fixed_cells']!=15240 or historical['script_sha256']!=audit.sha(OLD_SCRIPT):
        raise RuntimeError('Unexpected consolidated audit')
    hashes={str(p):audit.sha(p) for p in (SCRIPT,OLD_SCRIPT,DOC,AUDIT,LEGACY_RIDGE)}
    cases=[]; metadata=None; state=None
    for name,data,base in audit.SPECS[:2]:
        d,b=Path(data),Path(base)
        for p,h in historical['source_hashes'][name].items():
            if audit.sha(p)!=h: raise RuntimeError(f'Archived file changed: {p}')
            hashes[p]=h
        if audit.sha(d)!=EXPECTED[name]: raise RuntimeError('Unexpected dataset')
        meta=read(b/'run.json'); cfg=meta['config']; proto=cfg['protocol']; comp=read(b/'complete.json')
        if meta['config_sha256']!=hash_object(cfg) or cfg['state_sha256']!=STATE or cfg['data_sha256']!=EXPECTED[name] or not comp['complete'] or cfg['n_problems']!=192 or cfg['n_cells']!=4800:
            raise RuntimeError('Archived run incompatible')
        if (proto['style'],proto['response'],proto['tokens'],proto['decode'])!=('equations','compact',128,'greedy') or proto['bank']!=intervention_bank():
            raise RuntimeError('Unexpected historical solver protocol')
        # Match the exact historical code paths used by this observer. Other
        # historical analysis/training code may legitimately have changed.
        required=('solver.py','problems.py','scoring.py','interventions.py','bank.py','integrity.py','gate1_store.py')
        for p in [f'src/hypernetwork_plus/{k}' for k in required]+['configs/backbones.lock.json']:
            h=proto['code_hashes'][p]
            if audit.sha(p)!=h: raise RuntimeError(f'Historical execution source changed: {p}')
            hashes[p]=h
        if metadata is not None and metadata!=proto['model']: raise RuntimeError('Models differ across original splits')
        metadata=proto['model']; state=cfg['state_sha256']; hashes[str(b/'run.json')]=audit.sha(b/'run.json')
        # The null first token is used exclusively for a technical replay check.
        # No correctness, answer, trace or generated token is a feature.
        raw=b/'rows.jsonl'; actual_hash=audit.sha(raw)
        if actual_hash!=comp['rows_sha256']: raise RuntimeError(f'Raw generation hash mismatch: {raw}')
        hashes[str(raw)]=actual_hash
        null={}
        with raw.open() as f:
            for line in f:
                r=json.loads(line)
                if r['intervention_id']=='null':
                    if r['id'] in null or not r['token_ids']: raise RuntimeError('Invalid archived null row')
                    null[r['id']]=(r['prompt'],r['token_ids'][0])
        rows=[json.loads(line) for line in d.read_text().splitlines() if line.strip()]
        if len(rows)!=192 or len(null)!=192 or set(null)!={r['id'] for r in rows}:
            raise RuntimeError('Archived prompt roster differs')
        for r in rows:
            # Explicitly restrict the render input; never pass reference answers.
            prompt=render({k:r[k] for k in ('modulus','nodes','output')},'equations','compact')
            prev,first=null[r['id']]
            if prompt!=prev: raise RuntimeError('Prompt replay mismatch')
            cases.append(dict(id=r['id'],split=name,prompt=prompt,expected_first_token=first))
    if len(cases)!=384 or len({r['id'] for r in cases})!=384: raise RuntimeError('Wrong corpus')
    hashes[str(Path('src/hypernetwork_plus/gate1_store.py'))]=audit.sha('src/hypernetwork_plus/gate1_store.py')
    committed(hashes)
    return cases,metadata,state,hashes


def projection(dim):
    rng=np.random.default_rng(PROJECTION_SEED)
    return rng.choice(np.array([-1.,1.],dtype=np.float64),size=(dim,PROJECTION_DIM))/np.sqrt(dim)


def rms(v): return np.sqrt(np.mean(v*v))


def project(v,proj):
    v=np.asarray(v,dtype=np.float64); scale=rms(v)
    return np.r_[np.log1p(scale), (v/max(scale,1e-12))@proj]


def logit_features(logits):
    l=np.asarray(logits,dtype=np.float64)
    if l.ndim!=1 or len(l)<20 or not np.isfinite(l).all(): raise RuntimeError('Invalid logits')
    z=l-l.max(); q=np.exp(z); q/=q.sum(); sorted_l=np.sort(l)[::-1]; top=np.sort(q)[::-1]
    entropy=-float(np.sum(q*np.log(np.maximum(q,1e-300))))
    return np.array([entropy,top[0],sorted_l[0]-sorted_l[1],top[:5].sum(),top[:20].sum(),l.std()]),q


def contrast(a,b):
    a,b=np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64)
    na=np.linalg.norm(a); nb=np.linalg.norm(b)
    cos=float(np.dot(a,b)/max(na*nb,1e-12))
    return [float(np.linalg.norm(b-a)/max(na,1e-12)),float(1-np.clip(cos,-1,1))]


def sensitivity(base,other):
    features=[]
    for a,b in zip(base['context'],other['context']): features.extend(contrast(a,b))
    a,b=base['logits'],other['logits']; la,pa=logit_features(a); lb,pb=logit_features(b)
    m=(pa+pb)/2
    js=.5*np.sum(pa*(np.log(np.maximum(pa,1e-300))-np.log(np.maximum(m,1e-300))))+.5*np.sum(pb*(np.log(np.maximum(pb,1e-300))-np.log(np.maximum(m,1e-300))))
    features += [contrast(a-a.mean(),b-b.mean())[0],float(max(0,js)),*(lb[:3]-la[:3]),float(a.argmax()!=b.argmax())]
    return np.asarray(features,dtype=float)


def snapshot(s,inp):
    import torch
    # Use exactly the legacy full-prompt, no-cache forward. hidden_states[24]
    # is the final normalised stream in Llama, rather than raw layer output.
    s.sync(); start=time.perf_counter()
    with torch.inference_mode():
        out=s.model(**inp,use_cache=False,output_hidden_states=True)
        hs=out.hidden_states
        if len(hs)!=25 or any(h.ndim!=3 or h.shape[0]!=1 for h in hs): raise RuntimeError('Unexpected hidden state layout')
        def pool(h):
            h=h[0].float(); return [h.mean(0).cpu().numpy().astype(float),h[-1].cpu().numpy().astype(float)]
        embedding=pool(hs[0]); context=[v for i in DEPTHS for v in pool(hs[i])]
        logits=out.logits[0,-1].float().cpu().numpy().astype(float)
    del out,hs
    s.sync(); seconds=time.perf_counter()-start
    if any(not np.isfinite(v).all() for v in [*embedding,*context,logits]): raise RuntimeError('Nonfinite observation')
    return dict(embedding=embedding,context=context,logits=logits,seconds=seconds)


def observe(s,prompt,proj):
    """No reference, previous answer, correct flag, problem ID or solver outputs."""
    from hypernetwork_plus.bank import intervention_bank, apply_intervention, layer_map, valid_hook_counts
    import torch
    s.sync(); torch.cuda.reset_peak_memory_stats(); start=time.perf_counter(); inp=s.inputs(prompt)
    base=snapshot(s,inp); stats,_=logit_features(base['logits']); n=int(inp['input_ids'].shape[-1]);
    embed=np.concatenate([project(v,proj) for v in base['embedding']]); hidden=np.concatenate([project(v,proj) for v in base['context']]);
    s.sync(); passive_seconds=time.perf_counter()-start
    actions={a['id']:a for a in intervention_bank()}; differences=[]; counts={}; times=[]
    for aid in PROBES:
        action=actions[aid]
        with apply_intervention(s,action,audit=False) as seen: other=snapshot(s,inp)
        layers=layer_map(len(s.layers))[action['region']]
        if not valid_hook_counts(seen,layers) or any(v!=1 for v in seen['calls_by_layer'].values()): raise RuntimeError('Probe hook count mismatch')
        counts[aid]=seen['calls_by_layer'].copy(); differences.append(sensitivity(base,other)); times.append(other['seconds'])
    s.sync(); total=time.perf_counter()-start
    out=dict(embedding=embed.tolist(),confidence=np.r_[np.log1p(n),stats].tolist(),hidden=hidden.tolist(),
             sensitivity=np.stack(differences).tolist(),probe_ids=list(PROBES),hook_counts=counts,
             prompt_tokens=n,first_token=int(base['logits'].argmax()),base_forward_seconds=base['seconds'],
             passive_seconds=passive_seconds,probe_forward_seconds=times,observer_seconds=total,
             peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    return out,base['logits']


def validate_row(r):
    for k,n in [('embedding',34),('confidence',7),('hidden',102)]:
        if np.asarray(r[k]).shape!=(n,) or not np.isfinite(r[k]).all(): raise ValueError(f'Bad {k}')
    if r['probe_ids']!=list(PROBES) or np.asarray(r['sensitivity']).shape!=(6,18) or not np.isfinite(r['sensitivity']).all(): raise ValueError('Bad sensitivity')
    regions={'early':range(0,8),'middle':range(8,16),'late':range(16,24)}
    if set(r['hook_counts'])!=set(PROBES) or any(set(r['hook_counts'][k])!={str(i) for i in regions[k.split('_')[0]]} or any(v!=1 for v in r['hook_counts'][k].values()) for k in PROBES): raise ValueError('Bad hooks')
    if not (0<=r['base_forward_seconds']<=r['passive_seconds']<=r['observer_seconds'] and 0<=r['peak_reserved_mib']<=7000 and len(r['probe_forward_seconds'])==6 and all(np.isfinite(v) and v>=0 for v in r['probe_forward_seconds'])): raise ValueError('Resource limit or timing invalid')


def collect(smoke,resume,max_cases):
    from hypernetwork_plus.solver import Solver
    from hypernetwork_plus.integrity import state_digest
    from hypernetwork_plus.gate1_store import Ledger
    import torch
    cases,meta,expected,hashes=inputs(); out=OUT/('smoke' if smoke else 'collection')
    if smoke: cases=cases[:2]
    else:
        sp=OUT/'smoke'/'complete.json'
        if not sp.exists(): raise RuntimeError('Run smoke first')
        sr=read(sp)
        if not sr['pass'] or sr['source_hashes']!=hashes or sr['n']!=2: raise RuntimeError('Smoke incompatible')
        hashes={**hashes,str(sp):audit.sha(sp)}
    if (out/'complete.json').exists() or (out/'QUARANTINE').exists(): raise RuntimeError('Completed/quarantined run; preserve it')
    out.mkdir(parents=True,exist_ok=resume)
    with (out/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        start=time.monotonic(); s=Solver('smol17','cuda','bfloat16',4)
        actual=s.metadata();actual.pop('load_seconds_including_possible_download',None)
        if actual!=meta or state_digest(s.model)!=expected: raise RuntimeError('Historical solver state or environment differs')
        proj=projection(int(s.model.config.hidden_size)); config=dict(stage='smoke' if smoke else 'collection',source_hashes=hashes,model=meta,state=expected,probes=list(PROBES),depths=list(DEPTHS),projection_seed=PROJECTION_SEED,projection_dim=PROJECTION_DIM,budget_hours=HOURS,n=len(cases))
        plan=[(c['id'],'observe') for c in cases]
        ledger=Ledger(out/'ledger.sqlite3',config,plan,resume=resume); session=None; status='interrupted_or_failed'; prior=ledger.active_spent()
        try:
            if not (out/'run.json').exists(): write(out/'run.json',config)
            elif read(out/'run.json')!=config: raise RuntimeError('Run mismatch')
            # Technical control, never used as a predictor feature.
            first=cases[0]['prompt']; plain=s.logits(first).numpy().astype(float)
            session=ledger.add_session(datetime.now(timezone.utc).isoformat(),{'git_revision':git('rev-parse','HEAD'),'model_load_seconds':s.load_seconds},time.monotonic()-start)
            count=0
            for i in ledger.pending():
                if prior+time.monotonic()-start>=HOURS*3600 or (max_cases is not None and count>=max_cases): break
                c=cases[i]; tic=time.monotonic(); obs,logits=observe(s,c['prompt'],proj)
                if i==0 and not np.array_equal(plain,logits):
                    (out/'QUARANTINE').write_text('Hidden-state instrumentation changed baseline logits\n'); raise RuntimeError('Logit instrumentation mismatch')
                r=dict(id=c['id'],split=c['split'],ordinal=i,intervention_id='observe',session=session,prompt_sha256=hashlib.sha256(c['prompt'].encode()).hexdigest(),first_token_match=obs['first_token']==c['expected_first_token'],**obs)
                validate_row(r)
                ledger.record(i,r,time.monotonic()-tic,session,time.monotonic()-start);count+=1
                if len(ledger.completed)%12==0 or len(ledger.completed)==len(plan): print(f'{len(ledger.completed)}/{len(plan)} prompt observations',flush=True)
            if state_digest(s.model)!=expected or not np.array_equal(plain,s.logits(first).numpy().astype(float)):
                (out/'QUARANTINE').write_text('Model restoration failed\n'); raise RuntimeError('State or logits changed')
            status='checkpoint_state_verified'
            if len(ledger.completed)==len(plan):
                ledger.require_complete(); rows=ledger.rows(); matches=sum(r['first_token_match'] for r in rows)
                # The no-cache prefill path may differ from cached generation in
                # rare numerical ties; report explicitly and reject >1% mismatch.
                passed=matches/len(rows)>=.99
                p=out/'observations.jsonl'; tmp=out/'observations.jsonl.tmp';tmp.write_text(''.join(canonical(r)+'\n' for r in rows));tmp.replace(p)
                ledger.finish_session(session,time.monotonic()-start,'state_verified')
                write(out/'complete.json',dict(complete=True,**{'pass':passed},n=len(rows),source_hashes=hashes,observations_sha256=audit.sha(p),run_sha256=audit.sha(out/'run.json'),first_token_matches=matches,state_unchanged=True,recorded_active_hours=ledger.active_spent()/3600))
                status='complete_state_verified' if passed else 'complete_replay_failed'
                print(f'Completed: {matches}/{len(rows)} historical first tokens matched. Replay {"PASS" if passed else "FAIL"}.')
                if not passed: raise RuntimeError('Replay failed; preserve completed measurement, do not fit')
            else: print(f'Checkpoint {len(ledger.completed)}/{len(plan)}; resume if budget remains.')
        finally:
            if session is not None: ledger.finish_session(session,time.monotonic()-start,status)
            ledger.close()


def blocks(p,r):
    # The existing feature map's input branch does not use difficulty or answer.
    sanitized={k:p[k] for k in ('nodes','output','family')}; sanitized['difficulty']={}
    d=np.asarray(r['sensitivity'],dtype=float); residual=d-d.mean(0)
    rng=np.random.default_rng(int(hashlib.sha256(('shuffle:'+p['id']).encode()).hexdigest()[:16],16))
    return dict(input=audit.features(sanitized,'input'),embedding=r['embedding'],confidence=r['confidence'],hidden=r['hidden'],
                magnitude=np.r_[d.mean(0),np.abs(d).mean(0),d.std(0)].tolist(),pattern=residual.ravel().tolist(),
                shuffled_pattern=residual[rng.permutation(6)].ravel().tolist())


def design(train,test,keys):
    """Training-only standardisation, each feature block unit average scale."""
    a=[];b=[]
    for key in keys:
        x=np.asarray([r[key] for r in train],float);t=np.asarray([r[key] for r in test],float)
        mu=x.mean(0); sd=x.std(0); sd[sd<1e-8]=1.
        a.append((x-mu)/sd/np.sqrt(x.shape[1]));b.append((t-mu)/sd/np.sqrt(x.shape[1]))
    return np.concatenate(a,axis=1),np.concatenate(b,axis=1)


def fit_predict(train,test,y,keys):
    X,T=design(train,test,keys); mu=y.mean(0); Z=y-mu
    # Dual ridge, bounded by the number of training examples.
    w=np.linalg.solve(X@X.T+RIDGE*len(X)*np.eye(len(X)),Z)
    return T@X.T@w+mu


def evaluate(train,test,y,t,actions):
    rel=y-y.mean(1,keepdims=True); actual=t-t.mean(1,keepdims=True); mu=rel.mean(0); static=audit.argmax(mu); base=t[:,static]
    sse0=float(np.sum((actual-mu)**2)); ret=dict(n=len(t),static=int(base.sum()),static_action=actions[static],null=int(t[:,0].sum()),sse0=sse0,models={})
    for name,keys in BLOCKS.items():
        pred=fit_predict(train,test,rel,keys); sel=np.array([audit.argmax(v) for v in pred]); z=t[np.arange(len(t)),sel]; delta=z-base
        ret['models'][name]=dict(correct=int(z.sum()),wins=int((delta>0).sum()),losses=int((delta<0).sum()),sse=float(np.sum((pred-actual)**2)),choices=dict(Counter(actions[j] for j in sel)),selected_actions=[actions[j] for j in sel])
    return ret


def combine(res):
    ret=dict(n=sum(r['n'] for r in res),static=sum(r['static'] for r in res),null=sum(r['null'] for r in res),static_actions=[r['static_action'] for r in res],models={})
    ss0=sum(r['sse0'] for r in res)
    for name in BLOCKS:
        z=[r['models'][name] for r in res]; choices=Counter()
        for r in z: choices.update(r['choices'])
        ss=sum(r['sse'] for r in z)
        ret['models'][name]=dict(correct=sum(r['correct'] for r in z),wins=sum(r['wins'] for r in z),losses=sum(r['losses'] for r in z),relative_R2=1-ss/ss0 if ss0 else None,sse=ss,choices=dict(choices))
    return ret


def screen(cv,transfer):
    comparisons={'hidden':('prompt','confidence'),'magnitude':('prompt','confidence','hidden'),
                 'fingerprint':('prompt','confidence','hidden','magnitude','shuffled_fingerprint')}
    checks={}
    for name,controls in comparisons.items():
        checks[name]={}
        for split,r in [('discovery_cv',cv),('historical_validation',transfer)]:
            v=r['models'][name]; best=max(r['static'],r['null'],r.get('legacy_ridge',0),*(r['models'][c]['correct'] for c in controls)); best_sse=min(r['models'][c]['sse'] for c in controls)
            checks[name][split]=dict(gain_over_strongest_control_pp=100*(v['correct']-best)/r['n'],positive_relative_R2=v['relative_R2'] is not None and v['relative_R2']>0,lower_preference_error=v['sse']<best_sse,passed=(v['correct']-best)/r['n']>=.03 and v['relative_R2'] is not None and v['relative_R2']>0 and v['sse']<best_sse)
    selected=next((name for name in comparisons if all(x['passed'] for x in checks[name].values())),None)
    return dict(checks=checks,selected_for_future_fresh_test=selected,advance=selected is not None,stage='exploratory_resource_decision_only')


def analyze():
    cases,meta,state,hashes=inputs(); base=OUT/'collection'; complete=read(base/'complete.json'); cfg=read(base/'run.json'); smoke=OUT/'smoke'/'complete.json'; hashes[str(smoke)]=audit.sha(smoke)
    if (base/'QUARANTINE').exists() or not complete['complete'] or not complete['pass'] or not complete['state_unchanged'] or complete['n']!=384 or complete['source_hashes']!=hashes or cfg['source_hashes']!=hashes or complete['run_sha256']!=audit.sha(base/'run.json') or complete['observations_sha256']!=audit.sha(base/'observations.jsonl'):
        raise RuntimeError('Incomplete/incompatible collection')
    rows=[json.loads(s) for s in (base/'observations.jsonl').read_text().splitlines()];
    if len(rows)!=384 or len({r['id'] for r in rows})!=384: raise RuntimeError('Invalid observations')
    for c,r in zip(cases,rows):
        if r['id']!=c['id'] or r['split']!=c['split'] or r['prompt_sha256']!=hashlib.sha256(c['prompt'].encode()).hexdigest() or r['first_token_match']!=(r['first_token']==c['expected_first_token']): raise RuntimeError('Observation identity mismatch')
        validate_row(r)
    if sum(r['first_token_match'] for r in rows)!=complete['first_token_matches'] or complete['first_token_matches']/384<.99: raise RuntimeError('Replay count mismatch')
    lookup={r['id']:r for r in rows}; d,v=[audit.load(Path('.'),s) for s in audit.SPECS[:2]]
    if d['actions']!=v['actions']: raise RuntimeError('Bank mismatch')
    db=[blocks(p,lookup[p['id']]) for p in d['x']]; vb=[blocks(p,lookup[p['id']]) for p in v['x']]; folds=audit.folds(d['x'],5)
    def run(cols):
        y=d['y'][:,cols]; t=v['y'][:,cols]; acts=[d['actions'][i] for i in cols]; cross=[]
        for j in range(5):
            tr=np.flatnonzero(folds!=j); te=np.flatnonzero(folds==j)
            cross.append(evaluate([db[i] for i in tr],[db[i] for i in te],y[tr],y[te],acts))
        transfer=evaluate(db,vb,y,t,acts); novel=np.array([i for i,p in enumerate(v['x']) if p['template_key'] not in {q['template_key'] for q in d['x']}]);
        return dict(discovery_cv=combine(cross),historical_validation=combine([transfer]),novel_templates=combine([evaluate(db,[vb[i] for i in novel],y,t[novel],acts)]),fold_results=cross,transfer_details=transfer)
    full=run(list(range(25)));off=run([i for i,a in enumerate(d['actions']) if a not in PROBES])
    old=read(LEGACY_RIDGE)['results']['ridge']; old_cv=old['cvComparison']['correct']; old_val=old['validation']['correct']
    if (old_cv,old_val)!=(118,119): raise RuntimeError('Prior ridge benchmark differs')
    full['discovery_cv']['legacy_ridge']=old_cv; full['historical_validation']['legacy_ridge']=old_val
    decision=screen(full['discovery_cv'],full['historical_validation'])
    def timing(k):
        z=np.array([r[k] for r in rows]);return dict(mean=float(z.mean()),median=float(np.median(z)),p95=float(np.quantile(z,.95)))
    out=OUT/'analysis.json'
    write(out,dict(stage='retrospective_exploratory_only',source_hashes=hashes,collection_sha256=audit.sha(base/'complete.json'),full_bank=full,off_probe_bank=off,decision=decision,cost={k:timing(k) for k in ('base_forward_seconds','passive_seconds','observer_seconds','peak_reserved_mib')},first_token_matches=complete['first_token_matches']))
    for label in ('discovery_cv','historical_validation'):
        r=full[label];print(label, 'static',r['static'],'/',r['n'],{k:(a['correct'],round(a['relative_R2'],4) if a['relative_R2'] is not None else None) for k,a in r['models'].items()})
    print(json.dumps(decision,indent=2));print(out)


def main():
    ap=argparse.ArgumentParser(description=__doc__); sub=ap.add_subparsers(dest='command',required=True); c=sub.add_parser('collect');c.add_argument('--smoke',action='store_true');c.add_argument('--resume',action='store_true');c.add_argument('--max-cases',type=int);sub.add_parser('analyze');args=ap.parse_args();guard()
    if args.command=='collect':
        if args.max_cases is not None and args.max_cases<1: ap.error('positive max-cases required')
        collect(args.smoke,args.resume,args.max_cases)
    else: analyze()

if __name__=='__main__': main()
