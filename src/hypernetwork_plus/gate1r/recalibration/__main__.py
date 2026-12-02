"""Paired null-only calibration repair, separate from historical runs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
import time

from .. import calibration as old
from . import protocol as p

DATA = Path('data/gate1r/calibration_repair_v2')
RESULTS = Path('results/gate1r/calibration_repair_v2')
OLD_DATA = old.DATA / 'problems.jsonl'
OLD_REPORT = old.RESULTS / 'comparison_run1.json'
EXPECTED = '8f8165ace337d63464272d9b03fd62af4de7090f060501ed99e872fbd34d5bf6'
LOCK_HASH = '8a18c6ffa2e82e8cc9fc1bbe480fb4e19d03de948c807ff7f9c34c272b0c18d5'


def read_json(path):
    return json.loads(path.read_text())


def source_hash():
    here = Path('src/hypernetwork_plus/gate1r/recalibration')
    return hashlib.sha256(json.dumps({'legacy':old.source_fingerprint(), **{str(f):old.digest(f) for f in sorted(here.glob('*.py'))}},sort_keys=True).encode()).hexdigest()


def check_old():
    if old.digest(OLD_DATA) != EXPECTED or old.digest(old.LOCK) != LOCK_HASH:
        raise RuntimeError('Calibration v1 data or model lock differs from reviewed snapshot')
    report = read_json(OLD_REPORT)
    if report['dataset_sha256'] != EXPECTED or report['source_sha256'] != old.source_fingerprint():
        raise RuntimeError('Historical source differs from v1 report')
    return report


def prepare():
    report = check_old()
    data = old.read_rows(OLD_DATA)
    selected = p.select_rows(data)
    DATA.mkdir(parents=True, exist_ok=False)
    old.write_rows(DATA/'problems.jsonl', selected)
    audit = {}
    for alias in old.ALIASES:
        base = old.RESULTS / alias / report['attempts'][alias]
        meta, summary, complete = [read_json(base/f) for f in ('run.json','summary.json','complete.json')]
        if meta['dataset_sha256'] != EXPECTED or not complete['complete'] or old.digest(base/'rows.jsonl') != summary['rows_sha256'] or old.digest(base/'summary.json') != complete['summary_sha256']:
            raise RuntimeError(f'Historical output mismatch: {alias}')
        rows = old.read_rows(base/'rows.jsonl')
        if len(rows) != 112 or {r['id'] for r in rows} != {r['id'] for r in data}:
            raise RuntimeError('Incomplete v1 output')
        eos = meta['eos_token_id']
        eos = eos if isinstance(eos,list) else [eos]
        audit[alias] = {'original_eos':eos,'n':len(rows),'chat_end_seen_but_not_configured':sum(151645 not in eos and 151645 in r['token_ids'] for r in rows) if meta['architecture']=='qwen2' else 0,
                        'box_occurrences':sum('\\boxed' in r['text'] for r in rows), 'cap_count':sum(r['hit_token_cap'] for r in rows), 'strict_correct_count':sum(r['correct'] for r in rows)}
    old.write_json(DATA/'v1_audit.json',audit)
    old.write_json(DATA/'manifest.json',dict(stage='diagnostic_only_reused_calibration', source_sha256=source_hash(),dataset_sha256=old.digest(DATA/'problems.jsonl'),v1_dataset_sha256=EXPECTED,v1_report_sha256=old.digest(OLD_REPORT),lock_sha256=LOCK_HASH,seed=p.SEED,n=len(selected),family_counts=dict(Counter(r['family'] for r in selected)),condition_budgets=p.CONDITIONS,calls_per_model=sum(len(p.conditions(r)) for r in selected),v1_audit_sha256=old.digest(DATA/'v1_audit.json')))
    print(json.dumps(audit,indent=2));print('Prepared 28 previously exposed cases; 72 paired calls per backbone.')


def verify():
    check_old()
    m=read_json(DATA/'manifest.json')
    if m['source_sha256']!=source_hash() or m['dataset_sha256']!=old.digest(DATA/'problems.jsonl') or m['v1_report_sha256']!=old.digest(OLD_REPORT) or m['v1_audit_sha256']!=old.digest(DATA/'v1_audit.json'):
        raise RuntimeError('Frozen diagnostic input changed')
    rows=old.read_rows(DATA/'problems.jsonl')
    if rows!=p.select_rows(old.read_rows(OLD_DATA)):
        raise RuntimeError('Unexpected paired sample')
    if old.git('status','--porcelain','--','src','configs',str(DATA)):
        raise RuntimeError('Commit source, configuration and diagnostic data before execution')
    return rows,m


def summarize(rows):
    return dict(n=len(rows), accuracy=statistics.mean(r['correct'] for r in rows),valid_rate=statistics.mean(r['valid'] for r in rows),strict_accuracy=statistics.mean(r['strict_correct'] for r in rows),cap_rate=statistics.mean(r['hit_token_cap'] for r in rows), mean_tokens=statistics.mean(r['generated_tokens'] for r in rows),mean_seconds=statistics.mean(r['seconds'] for r in rows),peak_reserved_mib=max(r.get('cuda_peak_reserved_mib',0) for r in rows),parse_counts=dict(Counter(r['parse_status'] for r in rows)))


def make_summary(rows):
    return {c:{'by_kind':{k:summarize([r for r in rows if r['condition']==c and r['kind']==k]) for k in sorted({r['kind'] for r in rows if r['condition']==c})},'by_family':{f:summarize([r for r in rows if r['condition']==c and r['family']==f]) for f in sorted({r['family'] for r in rows if r['condition']==c})}} for c in p.CONDITIONS if any(r['condition']==c for r in rows)}


def run(alias, attempt, smoke):
    from ..solver import ScientificSolver
    rows,m=verify()
    if smoke:
        rows=[next(r for r in rows if r['kind']==k) for k in ('arithmetic','science')]
    out=RESULTS/alias/attempt
    out.mkdir(parents=True,exist_ok=False)
    solver=ScientificSolver(alias,old.LOCK)
    original=solver.eos
    solver.eos=p.eos_ids(original,solver.model.config.model_type,solver.tokenizer)
    meta={**solver.metadata(),'original_eos':original,'stage':'smoke' if smoke else 'diagnostic_only','attempt':attempt,'manifest_sha256':old.digest(DATA/'manifest.json'),'git_revision':old.git('rev-parse','HEAD'),'intervention':'null','conditions':p.CONDITIONS}
    old.write_json(out/'run.json',meta)
    plan=[]
    for row in rows:
        cs=list(p.conditions(row));random.Random(p.SEED+int(row['id'][:8],16)).shuffle(cs)
        plan.extend((row,c) for c in cs)
    results=[];start=time.monotonic()
    with (out/'rows.jsonl').open('x') as f:
        for row,c in plan:
            prompt=p.prompt(row,c)
            y=solver.generate(prompt,p.CONDITIONS[c])
            val,status=p.parse(y['text'],row['kind'])
            strict=old.prompt_score(row)[1](y['text'])[0]
            item=dict(id=row['id'],family=row['family'],kind=row['kind'],condition=c,token_budget=p.CONDITIONS[c],prompt=prompt,prediction=None if val is None else str(val),parse_status=status,valid=val is not None,correct=p.correct(val,row),strict_correct=p.correct(strict,row),**y)
            results.append(item);f.write(json.dumps(item,allow_nan=False)+'\n');f.flush()
            print(f'{alias}: {len(results)}/{len(plan)} {c}',flush=True)
    old.write_json(out/'summary.json',dict(groups=make_summary(results),rows_sha256=old.digest(out/'rows.jsonl'),wall_seconds=time.monotonic()-start))
    old.write_json(out/'complete.json',dict(complete=True,n=len(results),summary_sha256=old.digest(out/'summary.json')))


def report(attempt):
    dataset,_=verify()
    lookup={r['id']:r for r in dataset}
    expected={(r['id'],c) for r in dataset for c in p.conditions(r)}
    models={}
    for alias in old.ALIASES:
        out=RESULTS/alias/attempt
        meta,summary,comp=[read_json(out/f) for f in ('run.json','summary.json','complete.json')]
        rows=old.read_rows(out/'rows.jsonl')
        if (meta['stage']!='diagnostic_only' or meta['alias']!=alias or meta['manifest_sha256']!=old.digest(DATA/'manifest.json') or not comp['complete'] or comp['n']!=len(expected) or old.digest(out/'summary.json')!=comp['summary_sha256'] or old.digest(out/'rows.jsonl')!=summary['rows_sha256'] or len(rows)!=len(expected) or {(r['id'],r['condition']) for r in rows}!=expected):
            raise RuntimeError(f'Incomplete or incompatible attempt: {alias}')
        for r in rows:
            x=lookup[r['id']];v,s=p.parse(r['text'],x['kind'])
            if r['prompt']!=p.prompt(x,r['condition']) or r['token_budget']!=p.CONDITIONS[r['condition']] or r['correct']!=p.correct(v,x) or r['valid']!=(v is not None) or r['parse_status']!=s:
                raise RuntimeError('Inconsistent row')
        groups=make_summary(rows)
        if groups!=summary['groups']:
            raise RuntimeError('Summary mismatch')
        models[alias]=groups
        for c,g in groups.items():
            for k,v in g['by_kind'].items():
                print(f"{alias:16} {c:16} {k:10} acc={v['accuracy']:.1%} valid={v['valid_rate']:.1%} cap={v['cap_rate']:.1%}")
    old.write_json(RESULTS/f'comparison_{attempt}.json',dict(stage='diagnostic_only_reused_v1',models=models,manifest_sha256=old.digest(DATA/'manifest.json')))


def main():
    a=argparse.ArgumentParser(description=__doc__);s=a.add_subparsers(dest='command',required=True)
    s.add_parser('prepare');q=s.add_parser('run');q.add_argument('--model',choices=old.ALIASES,required=True);q.add_argument('--attempt',default='run1');q.add_argument('--smoke',action='store_true');q=s.add_parser('report');q.add_argument('--attempt',default='run1')
    args=a.parse_args();old.guard()
    if hasattr(args,'attempt') and not re.fullmatch(r'[A-Za-z0-9_-]{1,40}',args.attempt):a.error('Invalid attempt name')
    if args.command=='prepare':prepare()
    elif args.command=='run':run(args.model,args.attempt,args.smoke)
    else:report(args.attempt)


if __name__=='__main__':main()
