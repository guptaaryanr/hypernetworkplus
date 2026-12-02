"""Fixed CPU-side Bank C design, eligibility and exploratory cross-fit analysis."""
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from math import sqrt

ALIASES = ('smol17', 'megascience15')
LEVELS = (6, 8)
COORDS = tuple((r,t) for r in ('early','middle','late') for t in ('attention','mlp'))
TOKENS = 1024
PER_FAMILY = 12
HOURS = {'calibration': 3, 'discovery': 16}
CAL_SEEDS = {6:510001,8:512001}
DISC_SEEDS = {6:520001,8:522001}
ORDER_SEED = 530001
FAMILIES = ('aggregation/additive','aggregation/conditional','chain/conditional',
            'chain/multiplicative','shared/additive','shared/multiplicative')


def bank():
    """25 legacy actions + 12 sparse + 12 dense. Coordinates are region gains.
    Joint L2 displacement <=0.25, the largest single-coordinate displacement.
    Not a bound on functional effect, FLOPs, or layer-weighted perturbation.
    """
    out = [dict(id='null', group='A', gains=[1.0]*6)]
    for k,(region,target) in enumerate(COORDS):
        for gain in (.75,.90,1.10,1.25):
            a=[1.0]*6; a[k]=gain
            out.append(dict(id=f'{region}_{target}_{gain:.2f}',group='A',gains=a))
    # Six cycle edges: within-region co-modulation, cross-region counter-modulation.
    for k in range(6):
        j=(k+1)%6
        relation=1 if k%2==0 else -1
        for sign in (-1,1):
            a=[1.0]*6; a[k]=round(1+sign*.175,3); a[j]=round(1+sign*relation*.175,3)
            out.append(dict(id=f'C_pair_{k}_{j}_{"p" if sign==1 else "m"}',group='C_pair',gains=a))
    # Six preselected rows of an 8x8 Walsh-Hadamard sign design, plus negatives.
    # All six coordinates vary jointly. No signs selected using performance.
    for r in range(6):
        pattern=[(-1)**((r & j).bit_count()%2) for j in range(1,7)]
        for sign in (-1,1):
            a=[round(1+.1*sign*v,2) for v in pattern]
            out.append(dict(id=f'C_dense_{r}_{"p" if sign==1 else "m"}',group='C_dense',gains=a))
    if len(out)!=49 or len({a['id'] for a in out})!=49 or len({tuple(a['gains']) for a in out})!=49:
        raise AssertionError('Unexpected bank design')
    if any(displacement(a)>0.250000001 for a in out):
        raise AssertionError('Out-of-budget action')
    return out


def displacement(a):
    return sqrt(sum((g-1)**2 for g in a['gains']))


def expected_layers(n):
    if n<3: raise ValueError('Need at least three layers')
    return {f'{r}/{t}':list(range(i*n//3,(i+1)*n//3))
            for i,r in enumerate(('early','middle','late')) for t in ('attention','mlp')}


def summarize(rows):
    if not rows: raise ValueError('Empty group')
    n=len(rows)
    return dict(n=n, accuracy=sum(r['correct'] for r in rows)/n,
                valid_rate=sum(r['valid'] for r in rows)/n,
                strict_accuracy=sum(r.get('strict_correct',r['correct']) for r in rows)/n,
                accuracy_given_valid=(sum(r['correct'] for r in rows)/sum(r['valid'] for r in rows) if any(r['valid'] for r in rows) else None),
                cap_rate=sum(r['hit_token_cap'] for r in rows)/n,
                mean_seconds=sum(r['seconds'] for r in rows)/n,
                mean_tokens=sum(r['generated_tokens'] for r in rows)/n,
                peak_reserved_mib=max(r.get('cuda_peak_reserved_mib',0) for r in rows))


def eligibility(rows, problems):
    metrics=summarize(rows)
    by={f:summarize([r for r in rows if r['family']==f]) for f in FAMILIES}
    prior=max(Counter(p['answer'] for p in problems).values())/len(problems)
    checks={'non_saturated':.25<=metrics['accuracy']<=.75,
            'validity':metrics['valid_rate']>=.90,
            'truncation':metrics['cap_rate']<=.10,
            'multiple_families':sum(1/6<=v['accuracy']<=5/6 for v in by.values())>=4,
            'above_majority':metrics['accuracy']>=prior+.10,
            'preliminary_runtime':metrics['mean_seconds']*PER_FAMILY*len(FAMILIES)*len(bank())/3600 <= HOURS['discovery'],
            'memory_headroom':metrics['peak_reserved_mib']<=7000}
    return dict(metrics=metrics,by_family=by,majority_prior=prior,checks=checks,eligible=all(checks.values()))


def select(entries):
    """Baseline only; prefer common harder regime and MegaScience as new candidate."""
    for level in (8,6):
        if all(entries[m][str(level)]['eligible'] for m in ALIASES):
            return dict(status='eligible',primary='megascience15',secondary='smol17',nodes=level,matched_level=True)
    for m in ('megascience15','smol17'):
        for level in (8,6):
            if entries[m][str(level)]['eligible']:
                return dict(status='eligible',primary=m,secondary=None,nodes=level,matched_level=False)
    return dict(status='stop_no_eligible_backbone',primary=None,secondary=None,nodes=None,matched_level=False)


def analyze(problems, rows, actions):
    """Development-only descriptive opportunity and 3-fold out-of-fold label router.
    Each fold chooses its static and family policies using only other folds.
    No model at inference receives these labels. This is a privileged diagnostic.
    """
    ids=[p['id'] for p in problems]; order=[a['id'] for a in actions]
    lookup={(r['id'],r['intervention_id']):r for r in rows}
    if len(rows)!=len(lookup) or set(lookup)!={(i,a) for i in ids for a in order}:
        raise ValueError('Incomplete or duplicate matrix')
    groups={f:[p['id'] for p in problems if p['family']==f] for f in FAMILIES}
    if any(len(v)!=PER_FAMILY for v in groups.values()): raise ValueError('Wrong family counts')
    U=lambda i,a:int(lookup[i,a]['correct'])
    best=lambda pool,bank_ids:max(bank_ids,key=lambda a:sum(U(i,a) for i in pool))
    result={}
    for label,available in [('A_only',[a['id'] for a in actions if a['group']=='A']),('A_plus_C',order)]:
        static=best(ids,available)
        family={f:best(pool,available) for f,pool in groups.items()}
        oracle=sum(max(U(i,a) for a in available) for i in ids)/len(ids)
        static_acc=sum(U(i,static) for i in ids)/len(ids)
        family_acc=sum(U(i,family[f]) for f,pool in groups.items() for i in pool)/len(ids)
        folds={f:sorted(pool,key=lambda i:sha256(f'540001:{i}'.encode()).hexdigest()) for f,pool in groups.items()}
        out=[]; picks=[]
        for fold in range(3):
            test={f:[i for j,i in enumerate(pool) if j%3==fold] for f,pool in folds.items()}
            train={f:[i for j,i in enumerate(pool) if j%3!=fold] for f,pool in folds.items()}
            s=best([i for pool in train.values() for i in pool],available)
            fsel={f:best(pool,available) for f,pool in train.items()}
            picks.append(dict(fold=fold,static=s,family=fsel))
            for f,pool in test.items():
                for i in pool: out.append(dict(id=i,family=f,static=s,family_action=fsel[f],static_correct=U(i,s),family_correct=U(i,fsel[f]),null_correct=U(i,'null')))
        cv_s=sum(r['static_correct'] for r in out)/len(out)
        cv_f=sum(r['family_correct'] for r in out)/len(out)
        result[label]=dict(best_static=static,static_hindsight=static_acc,family_hindsight=family_acc,
                           family_choices=family,instance_oracle_hindsight=oracle,
                           structural_opportunity=family_acc-static_acc,total_opportunity=oracle-static_acc,
                           oof_static_accuracy=cv_s,oof_family_accuracy=cv_f,oof_gain=cv_f-cv_s,
                           oof_joint_selection_count=sum(r['family_action'].startswith('C_') for r in out),
                           oof_static_diagnostics=summarize([lookup[r['id'],r['static']] for r in out]),
                           oof_family_diagnostics=summarize([lookup[r['id'],r['family_action']] for r in out]),
                           oof_rows=out,fold_choices=picks)
    b=result['A_plus_C'];a=result['A_only'];null=sum(U(i,'null') for i in ids)/len(ids)
    screen={'gain_over_oof_static':b['oof_gain'],'gain_over_null':b['oof_family_accuracy']-null,
            'gain_over_A_only_router':b['oof_family_accuracy']-a['oof_family_accuracy'],
            'joint_selected':b['oof_joint_selection_count']>0}
    # A small screen is a resource decision, not a significance test.
    advance=(screen['gain_over_oof_static']>=.03 and screen['gain_over_null']>=.03
             and screen['gain_over_A_only_router']>=.03 and screen['joint_selected'])
    return dict(stage='exploratory_only',null_accuracy=null,comparison=result,screen=screen,
                advance_to_independent_validation=advance,
                per_action={a:summarize([lookup[i,a] for i in ids]) for a in order},
                per_family={f:{a:summarize([lookup[i,a] for i in pool]) for a in order} for f,pool in groups.items()})
