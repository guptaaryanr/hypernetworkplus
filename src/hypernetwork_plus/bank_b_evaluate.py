"""Bank B2: frozen-adapter development screen, plus frozen Bank A ridge.
No training, no validation/confirmation generation or policy refitting here.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import csv
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np

from .bank import intervention_bank, apply_intervention, layer_map, valid_hook_counts
from .bank_b_lora import attach, targets, RELATIVE_CAP
from .bank_b_train import (ARMS, SPECIALISTS, FAMILIES, EXPECTED_PARAMS, PILOT, PILOT_DATA,
                           current_sources, committed_hashes, locked_schedule, settings,
                           restore_factors, baseline, atomic_json)
from .gate1_data import prepare, audit, enrich
from .gate1_protocol import PRIMARY_STATE_SHA, protocol, sha_file, git_head
from .gate1_store import Ledger, schedule, hash_object, matrix
from .gate1_validation_analysis import bootstrap_indices, contrast, metric_rows
from .diagnostics import score_diagnostics
from .problems import read_jsonl, render

VERSION = 'bank-b2-dev-v1'
DATA_SEED = 430001
ORDER_SEED = 84001
SHUFFLE_SEED = 84002
N = 32
HOURS = 12
TOKENS = 128
STATIC_A = 'middle_mlp_0.75'
B_IDS = ('null',) + ARMS
FIXED_IDS = B_IDS + (STATIC_A,)
A_BANK = {a['id']: a for a in intervention_bank()}
TRAIN_DATA = Path('data/gate1/bank_b')
TRAIN_RUN = Path('results/gate1/bank_b/training')
REFINE = Path('results/gate1/smol17_structural_refinement.json')
RIDGE_SCRIPT = Path('scripts/gate1_structure_refinement.py')
A_DISCOVERY = Path('data/gate1/discovery.jsonl')
A_VALIDATION = Path('data/gate1/validation.jsonl')
A_DISCOVERY_RUN = Path('results/gate1/smol17_discovery')
A_VALIDATION_RUN = Path('results/gate1/smol17_validation')
PRE = Path('results/gate0/hardening/smol17_preflight.json')


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    atomic_json(path, data)


def verify_training():
    """Reverify the historical training lock, *not* load_plan's moving prior glob.
    Future evaluation datasets must not invalidate the historical training lock.
    """
    plan_path = TRAIN_DATA/'training_plan.json'
    data_path = TRAIN_DATA/'train.jsonl'
    audit_path = TRAIN_DATA/'train.audit.json'
    summary_path = TRAIN_RUN/'training_summary.json'
    summary, wrapped = read(summary_path), read(plan_path)
    plan, phash = wrapped['plan'], wrapped['plan_sha256']
    if hash_object(plan) != phash or summary['plan_sha256'] != phash or plan['settings'] != settings():
        raise RuntimeError('Training plan mismatch')
    if (plan['source_sha256'] != current_sources() or plan['pilot_sha256'] != sha_file(PILOT)
            or plan['data_sha256'] != sha_file(data_path) or plan['audit_sha256'] != sha_file(audit_path)
            or plan['base_state_sha256'] != PRIMARY_STATE_SHA):
        raise RuntimeError('Training provenance changed')
    paths = [plan_path, data_path, audit_path, summary_path, TRAIN_RUN/'budget.json', PILOT, PILOT_DATA]
    for f, h in plan['excluded_files'].items():
        if sha_file(f) != h:
            raise RuntimeError(f'Historical exclusion changed: {f}')
        paths.append(Path(f))
    expected = {Path(f) for f in plan['excluded_files']} | {data_path}
    # Dataset lock and all actual training schedules are verified again.
    ps = read_jsonl(data_path)
    if plan['arms'] != locked_schedule(ps):
        raise RuntimeError('Training schedule changed')
    manifest = read(audit_path)
    if manifest['dataset_sha256'] != plan['data_sha256'] or manifest['excluded_files'] != plan['excluded_files']:
        raise RuntimeError('Training audit changed')
    assert_disjoint(manifest)
    if (summary['status'] != 'B1 complete; no scientific effectiveness established'
            or set(summary['arms']) != set(ARMS) or summary['total_microsteps'] != 7296
            or summary['total_updates'] != 1824 or not summary['same_pooled_and_specialist_exposure']
            or not summary['same_token_exposure'] or summary['recorded_active_seconds'] > 12*3600
            or summary['crash_tail_unverified'] or summary['budget_sha256'] != sha_file(TRAIN_RUN/'budget.json')):
        raise RuntimeError('Training bank not qualified')
    exposure = {}
    for arm in ARMS:
        spec, entry = plan['arms'][arm], summary['arms'][arm]
        folder = TRAIN_RUN/arm
        report_path, artifact = folder/'report.json', folder/'adapter.safetensors'
        report = read(report_path)
        if (folder/'QUARANTINE').exists() or (folder/'checkpoint.pt').exists():
            raise RuntimeError(f'Unexpected unfinished arm: {arm}')
        if ({k:v for k,v in report.items() if k != 'records'} != {k:v for k,v in entry.items() if k != 'artifact_bytes'}
                or artifact.stat().st_size != entry['artifact_bytes'] or sha_file(artifact) != entry['adapter_sha256']
                or entry['rank'] != spec['rank'] or entry['plan_sha256'] != phash
                or entry['base_state_sha256'] != PRIMARY_STATE_SHA or not entry['reload_pass'] or not entry['restoration_pass']
                or entry['max_observed_relative_norm'] > RELATIVE_CAP*(1+1e-6)
                or entry['trainable_parameters'] != EXPECTED_PARAMS[entry['rank']]):
            raise RuntimeError(f'Artifact or report mismatch: {arm}')
        updates = report['records']
        observed = [r for update in updates for r in update['microsteps']]
        order = [pid for epoch in spec['epochs'] for pid in epoch]
        if ([r['id'] for r in observed] != order or len(updates) != spec['updates']
                or len(observed) != spec['microsteps'] or any(len(u['microsteps']) != 4 for u in updates)
                or any(u['projection']['max_relative_norm'] > RELATIVE_CAP*(1+1e-6) for u in updates)
                or any(sum(r[key] for r in observed) != entry[key] for key in ('prompt_tokens','target_tokens'))):
            raise RuntimeError(f'Exposure mismatch: {arm}')
        exposure[arm] = Counter(order)
        paths.extend([report_path, artifact])
    if exposure['pooled_full'] != exposure['pooled_total_matched'] or exposure['pooled_full'] != sum((exposure[a] for a in SPECIALISTS), Counter()):
        raise RuntimeError('Aggregate exposure mismatch')
    for key in ('prompt_tokens','target_tokens'):
        if summary['arms']['pooled_full'][key] != summary['arms']['pooled_total_matched'][key] or summary['arms']['pooled_full'][key] != sum(summary['arms'][a][key] for a in SPECIALISTS):
            raise RuntimeError('Aggregate token mismatch')
    paths += [Path(__file__).resolve().relative_to(Path.cwd().resolve()), Path('tests/test_bank_b_evaluate.py'),
              Path('docs/gate1_bank_b_evaluation.md'), REFINE, RIDGE_SCRIPT,
              Path('src/hypernetwork_plus/gate1_validation_analysis.py'), Path('src/hypernetwork_plus/gate1_validation.py'),
              Path('src/hypernetwork_plus/gate1_policies.py'), PRE]
    hashes = committed_hashes(sorted(set(paths)))
    return summary, hashes, expected


def assert_disjoint(report):
    if any(report[k][j] for k in ('overlap_rows','within_duplicate_rows') for j in ('id','graph_key','expression_key')):
        raise RuntimeError('Dataset collision under frozen fingerprints')


def ridge_module():
    spec = importlib.util.spec_from_file_location('locked_bank_a_ridge', RIDGE_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def frozen_ridge(ps):
    """Exactly the discovery-only lambda=1 candidate, never use validation labels.
    Also verify every previously recorded validation action as a regression test.
    """
    mod = ridge_module()
    D, UD, ids, dh = mod.load_split(A_DISCOVERY,A_DISCOVERY_RUN,'discovery')
    V, _, vids, vh = mod.load_split(A_VALIDATION,A_VALIDATION_RUN,'validation')
    ref = read(REFINE)
    if ids != vids or ids != list(A_BANK) or ref['results']['ridge']['selected'] != 1 or ref['static'] != STATIC_A:
        raise RuntimeError('Original ridge definition mismatch')
    prior = ref['source_sha256']
    for path,h in {**dh, **vh}.items():
        if prior[path] != h:
            raise RuntimeError('Original refinement inputs changed')
    # Original report contains the author's absolute path. Resolve by suffix, not location.
    script_hash = [v for k,v in prior.items() if k.endswith('/scripts/gate1_structure_refinement.py') or k=='scripts/gate1_structure_refinement.py']
    if script_hash != [sha_file(RIDGE_SCRIPT)]:
        raise RuntimeError('Original feature/selector code changed')
    # No evaluation correctness is passed to ridge; only training outcomes matter.
    all_ps = D+V+list(ps)
    U = np.vstack((UD, np.zeros((len(V)+len(ps),len(ids)), dtype=int)))
    K = mod.kernel([mod.structural_features(p) for p in all_ps])
    chosen = mod.ridge(U,K,list(range(len(D))),list(range(len(D),len(all_ps))),1.0)
    old = {r['id']:r['action'] for r in ref['results']['ridge']['validation_actions']}
    if old != {p['id']:ids[a] for p,a in zip(V,chosen[:len(V)])}:
        raise RuntimeError('Frozen ridge no longer reproduces previous actions')
    return {p['id']:ids[a] for p,a in zip(ps,chosen[len(V):])}


def check_problems(ps):
    if Counter(p['family'] for p in ps) != Counter({f:N for f in FAMILIES}):
        raise RuntimeError('Wrong development family balance')
    for p in ps:
        if (p['split'] != 'bank_b_development' or p['master_seed'] != DATA_SEED
                or p['modulus'] is not None or p['node_count'] != 6 or p['literal_bound'] != 13
                or enrich(p) != p):
            raise RuntimeError('Invalid development problem or metadata')


def current_data_paths(exclude=None):
    paths = set(Path('data/calibration').glob('*.jsonl')) | set(Path('data/gate1').rglob('*.jsonl')) | {PILOT_DATA}
    if exclude is not None:
        paths.discard(Path(exclude))
    return paths


def prepare_data(data):
    summary, hashes, expected = verify_training()
    if current_data_paths() != expected:
        raise RuntimeError('Unexpected dataset namespace before B2')
    mp = data.with_suffix('.audit.json')
    if data.exists() or mp.exists():
        raise FileExistsError('Development split already exists')
    prior = [p for f in sorted(expected) for p in read_jsonl(f)]
    ps = prepare(DATA_SEED,'bank_b_development',N,6,13,prior)
    check_problems(ps)
    report = audit(ps,prior); assert_disjoint(report)
    ridge = frozen_ridge(ps)
    data.parent.mkdir(parents=True,exist_ok=True)
    with data.open('x') as f:
        for p in ps: f.write(json.dumps(p,sort_keys=True,allow_nan=False)+'\n')
    report.update(version=VERSION, stage='bank_b_development', seed=DATA_SEED,
                  dataset_sha256=sha_file(data), training_plan_sha256=summary['plan_sha256'],
                  source_sha256=hashes, excluded_files={str(f):sha_file(f) for f in sorted(expected)},
                  ridge_actions=ridge, fixed_actions=list(FIXED_IDS), order_seed=ORDER_SEED)
    write_new(mp,report)
    print(json.dumps({'n':len(ps),'prior_n':report['prior_n'],'overlap':report['overlap_rows'],
                      'ridge_action_counts':dict(Counter(ridge.values())),
                      'n_calls':len(make_plan(ps,ridge)),'data_sha256':report['dataset_sha256']},indent=2))


def load_data(data, for_run=False):
    summary, hashes, expected = verify_training()
    mp=data.with_suffix('.audit.json'); man=read(mp)
    if (man['version']!=VERSION or man['stage']!='bank_b_development' or man['seed']!=DATA_SEED
            or man['dataset_sha256']!=sha_file(data) or man['training_plan_sha256']!=summary['plan_sha256']
            or man['source_sha256']!=hashes or man['fixed_actions']!=list(FIXED_IDS)
            or man['order_seed']!=ORDER_SEED or set(map(Path,man['excluded_files']))!=expected):
        raise RuntimeError('Development lock mismatch')
    if for_run and current_data_paths(data)!=expected:
        raise RuntimeError('Unexpected new datasets before development run')
    committed_hashes([data,mp])
    prior=[]
    for f,h in man['excluded_files'].items():
        if sha_file(f)!=h: raise RuntimeError('Exclusion changed')
        prior.extend(read_jsonl(f))
    ps=read_jsonl(data); check_problems(ps)
    check=audit(ps,prior); assert_disjoint(check)
    if any(man[k]!=check[k] for k in ('n','prior_n','overlap_rows','within_duplicate_rows')):
        raise RuntimeError('Audit does not reproduce')
    if man['ridge_actions']!=frozen_ridge(ps):
        raise RuntimeError('Frozen ridge choices differ')
    return ps,man,summary,mp


def make_plan(ps,ridge):
    """Each fixed arm once; one extra Bank A action iff ridge needs it.
    Filter a counterbalanced schedule over the union of possible actions.
    """
    if set(ridge)!={p['id'] for p in ps} or not set(ridge.values()).issubset(A_BANK):
        raise ValueError('Invalid ridge mapping')
    actions=list(FIXED_IDS)+[a for a in A_BANK if a not in FIXED_IDS and a in ridge.values()]
    wanted={p['id']:set(FIXED_IDS)|{ridge[p['id']]} for p in ps}
    result=[(p,a) for p,a in schedule(ps,[{'id':a} for a in actions],ORDER_SEED) if a in wanted[p]]
    if len(result)!=len(set(result)) or set(result)!={(p,a) for p,rs in wanted.items() for a in rs}:
        raise RuntimeError('Bad sparse plan')
    return result


@contextmanager
def swap_wrappers(original, wrappers):
    """Install already-loaded wrappers; remove even after generation failure."""
    if set(wrappers)!={k for k,_,_,_ in original}:
        raise RuntimeError('Cached wrapper keys differ')
    calls={k:0 for k in wrappers}; handles=[]
    def observer(k):
        def hook(module,args,out): calls[k]+=1
        return hook
    try:
        for key,parent,name,base in original:
            if getattr(parent,name) is not base or wrappers[key].base is not base:
                raise RuntimeError('Unexpected base projection identity')
        for key,parent,name,base in original:
            w=wrappers[key]; setattr(parent,name,w); handles.append(w.register_forward_hook(observer(key)))
        yield calls
    finally:
        for handle in handles: handle.remove()
        for _,parent,name,base in reversed(original): setattr(parent,name,base)


class CachedAdapters:
    def __init__(self,s,summary):
        from safetensors.torch import load_file
        self.original=targets(s.layers); self.arms={}
        for arm in ARMS:
            entry=summary['arms'][arm]; artifact=TRAIN_RUN/arm/'adapter.safetensors'
            if sha_file(artifact)!=entry['adapter_sha256']: raise RuntimeError('Adapter hash changed')
            with attach(s.layers,entry['rank'],seed=420101) as wrappers:
                restore_factors(wrappers,load_file(str(artifact),device='cpu'))
                for w in wrappers.values(): w.requires_grad_(False); w.eval()
                self.arms[arm]=dict(wrappers)
        if len(self.original)!=72: raise RuntimeError('Unexpected target count')

    def digest(self):
        result={}
        for arm, wrappers in self.arms.items():
            h=hashlib.sha256()
            for key,w in sorted(wrappers.items()):
                for name in ('A','B'):
                    t=getattr(w,name).detach().cpu().contiguous()
                    h.update(f'{key}.{name}:{tuple(t.shape)}:{t.dtype}\n'.encode())
                    h.update(t.numpy().tobytes())
            result[arm]=h.hexdigest()
        return result


@contextmanager
def execute_action(s,cache,aid):
    if aid in ARMS:
        with swap_wrappers(cache.original,cache.arms[aid]) as counts: yield counts
    elif aid in A_BANK:
        with apply_intervention(s,A_BANK[aid],audit=False) as stats: yield stats['calls_by_layer']
    else: raise ValueError(aid)


def expected_keys(aid,nlayers=24):
    if aid in ARMS:
        return {f'layers.{i}.{name}' for i in range(nlayers) for name in ('q_proj','v_proj','down_proj')}
    if aid=='null': return set()
    return {str(i) for i in layer_map(nlayers)[A_BANK[aid]['region']]}


def counts_ok(aid,counts,tokens):
    return set(counts)==expected_keys(aid) and all(v==tokens for v in counts.values()) and tokens>0


def action_pass(s,cache,aid,prompt,with_logits=False):
    with execute_action(s,cache,aid) as counts:
        logit=s.logits(prompt) if with_logits else None
        out=s.generate(prompt,TOKENS)
    if not counts_ok(aid,counts,out['generated_tokens']+int(with_logits)):
        raise RuntimeError(f'Unexpected executed-module counts: {aid}')
    return logit,out,dict(counts)


def preflight(s,cache,actions,prompt,base_logits,base_tokens):
    import torch
    from .integrity import state_digest
    checks=[]
    before=cache.digest()
    for aid in actions:
        logit,out,counts=action_pass(s,cache,aid,prompt,True)
        _,repeat,_=action_pass(s,cache,aid,prompt)
        ok=(bool(torch.isfinite(logit).all()) and (torch.equal(logit,base_logits) if aid=='null' else not torch.equal(logit,base_logits))
            and out['token_ids']==repeat['token_ids'] and torch.equal(s.logits(prompt),base_logits)
            and s.generate(prompt,TOKENS)['token_ids']==base_tokens)
        checks.append({'action':aid,'pass':ok,'calls':counts,'generated_tokens':out['generated_tokens'],
                       'seconds':out['seconds'],'peak_reserved_mib':out['cuda_peak_reserved_mib']})
        if not ok: raise RuntimeError(f'Technical evaluation preflight failed: {aid}')
    if cache.digest()!=before or state_digest(s.model)!=PRIMARY_STATE_SHA:
        raise RuntimeError('Preflight changed frozen state')
    return {'pass':True,'checks':checks,'state_sha256':PRIMARY_STATE_SHA,'factor_state_sha256':before}


def export(ledger,ps,plan,manifest,out):
    ledger.require_complete(); rows=ledger.rows()
    if {(r['id'],r['intervention_id']) for r in rows}!=set(plan): raise RuntimeError('Incomplete export')
    fixed=[r for r in rows if r['intervention_id'] in FIXED_IDS]
    U=matrix(fixed,ps,[{'id':a} for a in FIXED_IDS])
    for name,subtract in (('correctness_matrix.csv',False),('response_matrix.csv',True)):
        target=out/name; tmp=target.with_suffix('.csv.tmp')
        with tmp.open('w',newline='') as f:
            w=csv.writer(f); w.writerow(['id','family',*FIXED_IDS])
            for p,u in zip(ps,U): w.writerow([p['id'],p['family'],*[v-u[0] if subtract else v for v in u]])
        tmp.replace(target)
    path=out/'rows.jsonl'; tmp=path.with_suffix('.jsonl.tmp')
    with tmp.open('w') as f:
        for r in rows: f.write(json.dumps(r,sort_keys=True,allow_nan=False)+'\n')
    tmp.replace(path)
    atomic_json(out/'complete.json',{'complete':True,'stage':'bank_b_development','n_problems':len(ps),'n_results':len(rows),
                 'n_fixed_cells':len(fixed),'n_extra_ridge_cells':len(rows)-len(fixed),'rows_sha256':sha_file(path),
                 'matrix_sha256':sha_file(out/'correctness_matrix.csv'),'response_matrix_sha256':sha_file(out/'response_matrix.csv'),
                 'recorded_active_hours_at_export':ledger.active_spent()/3600,'completed_episode_hours':ledger.spent()/3600})


def run(data,out,resume=False,max_new_calls=None):
    # Import solver before torch to preserve its CUDA deterministic environment setup.
    from .solver import Solver
    from .integrity import state_digest
    import torch
    ps,man,summary,mp=load_data(data,True); plan=make_plan(ps,man['ridge_actions'])
    if max_new_calls is not None and max_new_calls<1: raise ValueError('Positive call limit required')
    out.mkdir(parents=True,exist_ok=resume)
    if (out/'QUARANTINE').exists() or (out/'complete.json').exists(): raise RuntimeError('Run quarantined or already complete')
    with (out/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        started=time.perf_counter(); utc=datetime.now(timezone.utc).isoformat()
        s=Solver('smol17','cuda','bfloat16',4)
        cfg_a=protocol(s); old=read(PRE)
        if not old['pass'] or cfg_a!=old['protocol'] or hash_object(cfg_a)!=old['protocol_sha256']:
            raise RuntimeError('Original Bank A preflight mismatch')
        prompt,base_logits,base_tokens=baseline(s)
        cache=CachedAdapters(s,summary); s.model.eval()
        if any(p.requires_grad for p in s.model.parameters()) or state_digest(s.model)!=PRIMARY_STATE_SHA:
            raise RuntimeError('Unexpected base state or trainable weights')
        factors=cache.digest(); capacity=torch.cuda.get_device_properties(0).total_memory/2**20
        cfg={'version':VERSION,'protocol':cfg_a,'tokens':TOKENS,'training_plan_sha256':summary['plan_sha256'],
             'training_summary_sha256':sha_file(TRAIN_RUN/'training_summary.json'),'data_sha256':sha_file(data),
             'manifest_sha256':sha_file(mp),'source_sha256':man['source_sha256'],'plan_sha256':hash_object(plan),
             'factor_state_sha256':factors,'n_cells':len(plan),'fixed_actions':list(FIXED_IDS),'active_budget_hours':HOURS}
        ledger=Ledger(out/'ledger.sqlite3',cfg,plan,resume=resume)
        prior=ledger.active_spent(); session=None; status='interrupted'; complete=False
        try:
            session=ledger.add_session(utc,{'git_revision':git_head(),'state_sha256':PRIMARY_STATE_SHA},time.perf_counter()-started)
            atomic_json(out/'run.json',{'config':cfg,'config_sha256':hash_object(cfg)})
            used={a for _,a in plan}; actions=list(FIXED_IDS)+[a for a in A_BANK if a in used and a not in FIXED_IDS]
            technical=preflight(s,cache,actions,prompt,base_logits,base_tokens)
            write_new(out/f'preflight_session_{session}.json',technical)
            if any(r['peak_reserved_mib']>.9*capacity for r in technical['checks']): raise RuntimeError('Memory limit exceeded in preflight')
            by_id={p['id']:p for p in ps}; new=0
            for ordinal in ledger.pending():
                if prior+time.perf_counter()-started>=HOURS*3600 or (max_new_calls is not None and new>=max_new_calls): break
                pid,aid=plan[ordinal]; p=by_id[pid]; text=render(p,'equations','compact'); t=time.perf_counter()
                _,y,counts=action_pass(s,cache,aid,text)
                if y['cuda_peak_reserved_mib']>.9*capacity: raise RuntimeError('Memory limit exceeded')
                row={'ordinal':ordinal,'session':session,'id':pid,'family':p['family'],'template_id':p['template_id'],
                     'template_key':p['template_key'],'intervention_id':aid,'prompt':text,'answer':p['answer'],'difficulty':p['difficulty'],
                     'actual_action':aid,'observed_module_calls':counts,
                     'adapter_sha256':summary['arms'][aid]['adapter_sha256'] if aid in ARMS else None,
                     **y,**score_diagnostics(p,y['text'])}
                row['episode_seconds']=time.perf_counter()-t
                ledger.record(ordinal,row,row['episode_seconds'],session,time.perf_counter()-started); new+=1
                if len(ledger.completed)%24==0 or len(ledger.completed)==len(plan):
                    print(f'{len(ledger.completed)}/{len(plan)} cells; {ledger.spent()/3600:.2f} episode hours',flush=True)
            complete=len(ledger.completed)==len(plan)
            status='complete_state_verified' if complete else 'checkpoint_state_verified'
        except KeyboardInterrupt:
            status='interrupted_state_verified'
            raise
        except BaseException:
            (out/'QUARANTINE').write_text('Execution failed; review before use.\n')
            status='quarantined'
            raise
        finally:
            try:
                if (state_digest(s.model)!=PRIMARY_STATE_SHA or cache.digest()!=factors or
                        any(p.requires_grad for p in s.model.parameters()) or
                        not torch.equal(s.logits(prompt),base_logits) or s.generate(prompt,TOKENS)['token_ids']!=base_tokens):
                    raise RuntimeError('Frozen state or baseline changed')
            except BaseException:
                (out/'QUARANTINE').write_text('State restoration not verified.\n'); status='quarantined'; raise
            finally:
                if session is not None: ledger.finish_session(session,time.perf_counter()-started,status)
                ledger.close()
        if complete:
            # Reopen only after a verified state check. Export complete results, never partial scores.
            l=Ledger(out/'ledger.sqlite3',cfg,plan,resume=True)
            try: export(l,ps,plan,man,out)
            finally: l.close()
            print('Complete Bank B development results exported.')
        else: print(f'Checkpoint saved: {len(ledger.completed)}/{len(plan)}. Do not inspect partial scores.')


def matched_policy(p):
    return 'specialist_'+p['family'].replace('/','_')


def fitted_choices(ps,U):
    """Development-only family policy, over B (including null), not Bank A."""
    return {f:B_IDS[int(np.argmax(U[[i for i,p in enumerate(ps) if p['family']==f],:len(B_IDS)].sum(axis=0)))] for f in FAMILIES}


def shuffle_control(ps,table,actions,draws=1000):
    """Shuffle the complete assignment across recipients, exact marginal; no new inference."""
    rng=np.random.default_rng(SHUFFLE_SEED); a=np.array(actions); scores=[]
    for _ in range(draws):
        scores.append(sum(table[(p['id'],str(j))]['correct'] for p,j in zip(ps,rng.permutation(a)))/len(ps))
    return {'draws':draws,'mean_accuracy':float(np.mean(scores)),'central95_accuracy':[float(x) for x in np.quantile(scores,[.025,.975])],
            'marginal':dict(Counter(actions)),'note':'Descriptive same-marginal shuffled routing, not a confirmatory p-value.'}


def analyse(data,run_dir,out):
    ps,man,summary,mp=load_data(data); plan=make_plan(ps,man['ridge_actions'])
    if (run_dir/'QUARANTINE').exists(): raise RuntimeError('Quarantined run')
    complete=read(run_dir/'complete.json'); meta=read(run_dir/'run.json'); cfg=meta['config']
    if (not complete['complete'] or complete['stage']!='bank_b_development' or complete['n_results']!=len(plan)
            or cfg['data_sha256']!=sha_file(data) or cfg['manifest_sha256']!=sha_file(mp)
            or cfg['source_sha256']!=man['source_sha256'] or cfg['training_summary_sha256']!=sha_file(TRAIN_RUN/'training_summary.json')
            or cfg['plan_sha256']!=hash_object(plan) or meta['config_sha256']!=hash_object(cfg)):
        raise RuntimeError('Run provenance mismatch')
    for name,key in (('rows.jsonl','rows_sha256'),('correctness_matrix.csv','matrix_sha256'),('response_matrix.csv','response_matrix_sha256')):
        if sha_file(run_dir/name)!=complete[key]: raise RuntimeError('Export hash mismatch')
    table={}; pmap={p['id']:p for p in ps}
    rows=read_jsonl(run_dir/'rows.jsonl')
    for r in rows:
        key=(r['id'],r['intervention_id']); aid=key[1]; p=pmap[key[0]]
        if key in table or not 0<=r['ordinal']<len(plan) or plan[r['ordinal']]!=key:
            raise RuntimeError('Duplicate or unexpected cell')
        if (r['prompt']!=render(p,'equations','compact') or r['answer']!=p['answer'] or r['family']!=p['family']
                or r['actual_action']!=aid or not counts_ok(aid,r['observed_module_calls'],r['generated_tokens'])
                or r['adapter_sha256']!=(summary['arms'][aid]['adapter_sha256'] if aid in ARMS else None)
                or any(r[k]!=v for k,v in score_diagnostics(p,r['text']).items())):
            raise RuntimeError('Raw score/action mismatch')
        table[key]=r
    if set(table)!=set(plan): raise RuntimeError('Incomplete sparse results')
    U=np.asarray([[int(table[(p['id'],a)]['correct']) for a in FIXED_IDS] for p in ps])
    for name,M in (('correctness_matrix.csv',U),('response_matrix.csv',U-U[:,:1])):
        with (run_dir/name).open(newline='') as f: saved=list(csv.reader(f))
        if saved!=[['id','family',*FIXED_IDS]]+[[p['id'],p['family'],*map(str,u)] for p,u in zip(ps,M)]:
            raise RuntimeError('Matrix differs from raw rows')
    choices=fitted_choices(ps,U); idx=bootstrap_indices(ps)
    actions={'matched_specialist':[matched_policy(p) for p in ps], 'family_fitted_B':[choices[p['family']] for p in ps],
             'frozen_A_ridge':[man['ridge_actions'][p['id']] for p in ps]}
    fixed={a:[table[(p['id'],a)] for p in ps] for a in FIXED_IDS}
    policies={k:[table[(p['id'],a)] for p,a in zip(ps,rs)] for k,rs in actions.items()}
    best_B=B_IDS[int(np.argmax(U[:,:len(B_IDS)].sum(axis=0)))]; best=FIXED_IDS[int(np.argmax(U.sum(axis=0)))];
    def compare(a,b):
        return {field:contrast([int(x[key]) for x in a],[int(x[key]) for x in b],idx) for field,key in (('strict','correct'),('secondary','secondary_correct'))}
    report={'status':'BANK B DEVELOPMENT ONLY; no H1 confirmation', 'n':len(ps),'data_sha256':sha_file(data),
            'run_complete_sha256':sha_file(run_dir/'complete.json'),'best_fixed_B':best_B,'best_fixed_including_A':best,
            'fixed':{a:metric_rows(rs) for a,rs in fixed.items()},'policies':{a:metric_rows(rs) for a,rs in policies.items()},
            'candidate_family_mapping_B':choices,'candidate_mapping_in_sample':True,
            'paired_policy_vs_fixed':{p:{a:compare(rs,b) for a,b in fixed.items()} for p,rs in policies.items()},
            'fixed_vs_null':{a:compare(rs,fixed['null']) for a,rs in fixed.items() if a!='null'},
            'shuffled_routing':{p:shuffle_control(ps,table,actions[p]) for p in ('matched_specialist','family_fitted_B')},
            'by_family':{f:{a:metric_rows([r for r in rs if r['family']==f]) for a,rs in {**fixed,**policies}.items()} for f in FAMILIES},
            'opportunity_B':{'V_static_empirical':float(U[:,:len(B_IDS)].mean(axis=0).max()),
                'V_family_empirical':float(np.mean([U[i,B_IDS.index(choices[p['family']])] for i,p in enumerate(ps)])),
                'V_instance_empirical':float(U[:,:len(B_IDS)].max(axis=1).mean())},
            'note':'Family-fitted policy and best fixed selection are in-sample. Frozen Bank A ridge is prospective on these data; no further tuning.'}
    write_new(out,report)
    print(json.dumps({'status':report['status'],'fixed_correct':{a:round(v['accuracy']*len(ps)) for a,v in report['fixed'].items()},
                      'policy_correct':{a:round(v['accuracy']*len(ps)) for a,v in report['policies'].items()},
                      'candidate_family_mapping_B':choices},indent=2))


def main():
    ap=argparse.ArgumentParser(); sub=ap.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare'); p.add_argument('--out',type=Path,required=True)
    r=sub.add_parser('run'); r.add_argument('--data',type=Path,required=True); r.add_argument('--out',type=Path,required=True); r.add_argument('--resume',action='store_true'); r.add_argument('--max-new-calls',type=int)
    a=sub.add_parser('analyse'); a.add_argument('--data',type=Path,required=True); a.add_argument('--run',type=Path,required=True); a.add_argument('--out',type=Path,required=True)
    x=ap.parse_args()
    if x.command=='prepare': prepare_data(x.out)
    elif x.command=='run': run(x.data,x.out,x.resume,x.max_new_calls)
    else: analyse(x.data,x.run,x.out)

if __name__=='__main__': main()
