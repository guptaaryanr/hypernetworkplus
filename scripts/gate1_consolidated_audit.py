"""Read-only CPU analysis of four existing Gate 1 response matrices.
Run from repository root, in gate1r worktree. Requires NumPy only.
No inference, no holdout access. Refuses to overwrite output.
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

SPECS = (
    ('A-discovery','data/gate1/discovery.jsonl','results/gate1/smol17_discovery'),
    ('A-validation','data/gate1/validation.jsonl','results/gate1/smol17_validation'),
    ('B-development','data/gate1/bank_b/development.jsonl','results/gate1/bank_b/development'),
    ('C-discovery','data/gate1r/bankc_v1/discovery_n6.jsonl','results/gate1r/bankc_v1/discovery/megascience15/n6/run1'),
)
FAMILIES = ('aggregation/additive','aggregation/conditional','chain/conditional','chain/multiplicative','shared/additive','shared/multiplicative')
OPS = ('+','-','*','min','max')
MODES = ('family','structure','input','numeric_oracle')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_read(path):
    return json.loads(Path(path).read_text())


def load(root, spec):
    name, data, base = spec
    data, base = root/data, root/base
    rows = [json.loads(s) for s in data.read_text().splitlines() if s.strip()]
    cfile, rfile = base/'correctness_matrix.csv', base/'response_matrix.csv'
    with cfile.open(newline='') as f:
        header,*matrix = list(csv.reader(f))
    with rfile.open(newline='') as f:
        rh,*response = list(csv.reader(f))
    if rh != header or header[:3] != ['id','family','null'] or len(set(header))!=len(header):
        raise ValueError(f'{name}: invalid header')
    if len(matrix)!=len(rows) or len(response)!=len(rows):
        raise ValueError(f'{name}: row count mismatch')
    for x,a,b in zip(rows,matrix,response):
        if a[:2]!=[x['id'],x['family']] or a[:2]!=b[:2] or len(a)!=len(header) or len(b)!=len(header) or any(v not in ('0','1') for v in a[2:]):
            raise ValueError(f'{name}: invalid rows')
    y=np.array([r[2:] for r in matrix],dtype=int)
    r=np.array([r[2:] for r in response],dtype=int)
    if not np.array_equal(r,y-y[:,:1]):
        raise ValueError(f'{name}: response matrix mismatch')
    if len({x['id'] for x in rows})!=len(rows):
        raise ValueError(f'{name}: duplicate IDs')
    comp=json_read(base/'complete.json')
    if not comp['complete']:
        raise ValueError(f'{name}: incomplete experiment')
    for p,k in ((cfile,'matrix_sha256'),(rfile,'response_matrix_sha256')):
        expected=comp.get('files',{}).get(p.name,comp.get(k))
        if expected is None or sha(p)!=expected:
            raise ValueError(f'{name}: completion hash mismatch: {p}')
    return dict(name=name,x=rows,y=y,actions=header[2:], hashes={str(p.relative_to(root)):sha(p) for p in (data,cfile,rfile,base/'complete.json')})


def argmax(a):
    """Stable first-in-bank tie rule (numerical tolerance only)."""
    a=np.asarray(a)
    return int(np.flatnonzero(a>=a.max()-1e-12)[0])


def centered(y):
    return y-y.mean(0)[None,:]-y.mean(1)[:,None]+y.mean()


def describe(d):
    y=d['y']; n,m=y.shape; x=d['x']; static=argmax(y.mean(0)); row=y.sum(1)
    groups={f:np.array([p['family']==f for p in x]) for f in FAMILIES}
    family=sum(int(y[g].sum(0).max()) for g in groups.values())
    h=np.array([np.mean(y[:,j]!=y[:,k]) for j in range(m) for k in range(j)])
    return dict(n=n,m=m,null=int(y[:,0].sum()),static=int(y[:,static].sum()),static_action=d['actions'][static],family=family,oracle=int((row>0).sum()),always_correct=int((row==m).sum()),always_wrong=int((row==0).sum()),variable=int(((row>0)&(row<m)).sum()),baseline_fail_rescued=int(((y[:,0]==0)&(row>0)).sum()),baseline_success_harmed=int(((y[:,0]==1)&(row<m)).sum()),mean_action_disagreement=float(h.mean()),duplicate_action_pairs=int((h==0).sum()),near_duplicate_pairs=int((h<=.05).sum()))


class RNG:
    """32-bit xorshift, matching the reference JavaScript experiment."""
    def __init__(self,seed): self.s=seed&0xffffffff
    def random(self):
        s=self.s; s^=(s<<13)&0xffffffff; s^=s>>17; s^=(s<<5)&0xffffffff; self.s=s&0xffffffff
        return self.s/4294967296
    def shuffle(self,seq):
        seq=list(seq)
        for i in range(len(seq)-1,0,-1):
            j=int(self.random()*(i+1)); seq[i],seq[j]=seq[j],seq[i]
        return seq


def trade(y,rng):
    n,m=y.shape; a,b=int(rng.random()*n),int(rng.random()*n)
    if a==b: return
    u=np.flatnonzero((y[a]==1)&(y[b]==0)); v=np.flatnonzero((y[a]==0)&(y[b]==1))
    if not len(u) or not len(v): return
    s=rng.shuffle(list(u)+list(v)); k=len(u)
    y[a,s[:k]]=1; y[b,s[:k]]=0; y[a,s[k:]]=0; y[b,s[k:]]=1


def spectrum(y):
    # Exact NumPy SVD replaces approximate power iteration in reference analysis.
    s=np.linalg.svd(centered(y),compute_uv=False)**2
    return np.array([s[0],s[:3].sum()])/s.sum() if s.sum()>0 else np.zeros(2)


def geometry(d):
    y=d['y']; n,m=y.shape; total=np.sum((y-y.mean())**2)
    if total<=0: raise ValueError('Degenerate matrix')
    row=m*np.sum((y.mean(1)-y.mean())**2)/total
    col=n*np.sum((y.mean(0)-y.mean())**2)/total
    obs=spectrum(y); r=RNG(601001+n+m); z=y.copy()
    for _ in range(30*n): trade(z,r)
    null=[]
    for _ in range(99):
        for _ in range(5*n): trade(z,r)
        null.append(spectrum(z))
    assert np.array_equal(z.sum(0),y.sum(0)) and np.array_equal(z.sum(1),y.sum(1))
    null=np.array(null)
    return dict(row_fraction=float(row),column_fraction=float(col),interaction_fraction=float(1-row-col),observed=obs.tolist(),margin_null_median=np.sort(null,axis=0)[49].tolist(),margin_null_95=np.sort(null,axis=0)[94].tolist(),exceedances=(null>=obs).sum(0).tolist(),draws=99)


def features(p,mode):
    nodes=p['nodes']; d=p['difficulty']; family=[int(p['family']==f) for f in FAMILIES]
    if mode=='family': return family
    depths={}; fan=defaultdict(int)
    for q in nodes:
        refs=[v for v in q['args'] if isinstance(v,str)]
        depths[q['name']]=1+max([depths[v] for v in refs],default=0)
        for v in refs: fan[v]+=1
    literals=[v for q in nodes for v in q['args'] if type(v)==int]
    structure=family+[depths[p['output']],max(fan.values(),default=0),sum(v>1 for v in fan.values()),len(literals)]
    structure += [sum(q['op']==op for q in nodes) for op in OPS]
    for q in nodes: structure += [int(q['op']==o) for o in OPS]+[sum(isinstance(v,str) for v in q['args'])]
    structure += [depths[q['name']] for q in nodes]
    if mode=='structure': return structure
    inp=structure+[np.mean(literals),max(literals),min(literals),np.sqrt(np.mean(np.square(literals))),literals.count(0),literals.count(1)]
    inp += [a if type(a)==int else -1 for q in nodes for a in q['args']]
    if mode=='input': return inp
    if mode!='numeric_oracle': raise ValueError(mode)
    # Deliberately privileged control, not a deployable feature set.
    return inp+[np.log1p(d['max_abs_intermediate']),np.log1p(d['mean_abs_intermediate']),d['negative_intermediates'],d['zero_intermediates'],d['answer_digits'],d['negative_answer']]


def ridge(x,y,t):
    x,y,t=map(lambda a:np.asarray(a,dtype=float),(x,y,t)); mu=x.mean(0); sd=x.std(0); sd[sd==0]=1
    x=(x-mu)/sd; t=(t-mu)/sd; ym=y.mean(0)
    w=np.linalg.solve(x.T@x+.25*len(x)*np.eye(x.shape[1]),x.T@(y-ym))
    return t@w+ym


def fnv(s):
    h=2166136261
    for c in s: h=((h^ord(c))*16777619)&0xffffffff
    return h


def folds(x,k,anchor=False):
    gs=defaultdict(list)
    for i,p in enumerate(x): gs[p['template_key']].append(i)
    if anchor:
        keys=sorted(RNG(604001).shuffle(gs),key=lambda v:-len(gs[v]))
    else:
        keys=sorted(gs,key=lambda v:(-len(gs[v]),fnv('20261202:'+v)))
    sizes=[0]*k; by=[defaultdict(int) for _ in range(k)]; out=np.empty(len(x),dtype=int)
    for key in keys:
        ix=gs[key]; f=x[ix[0]]['family']; j=min(range(k),key=lambda j:(by[j][f],sizes[j],j))
        for i in ix: out[i]=j; sizes[j]+=1; by[j][x[i]['family']]+=1
    return out


def subset(d,ix):
    ix=list(ix)
    return dict(d,x=[d['x'][i] for i in ix],y=d['y'][ix])


def predict(train,test):
    y=train['y']; ty=test['y']; a=argmax(y.mean(0)); base=ty[:,a]; rel=y-y.mean(1,keepdims=True); actual=ty-ty.mean(1,keepdims=True)
    sse0=float(np.sum((actual-rel.mean(0))**2)); result={'n':len(ty),'static':int(base.sum()),'static_action':train['actions'][a]}
    for mode in MODES:
        p=ridge([features(v,mode) for v in train['x']],rel,[features(v,mode) for v in test['x']]); sel=np.array([argmax(r) for r in p]); z=ty[np.arange(len(ty)),sel]; delta=z-base
        result[mode]=dict(correct=int(z.sum()),wins=int((delta>0).sum()),losses=int((delta<0).sum()),delta=int(delta.sum()),sse=float(np.sum((p-actual)**2)),sse0=sse0)
    return result


def aggregate(splits):
    ret=dict(n=sum(x['n'] for x in splits),static=sum(x['static'] for x in splits),static_actions=[x['static_action'] for x in splits],models={})
    for mode in MODES:
        v=[x[mode] for x in splits]; ret['models'][mode]={k:sum(z[k] for z in v) for k in ('correct','wins','losses','delta')}
        ret['models'][mode]['relative_R2']=1-sum(z['sse'] for z in v)/sum(z['sse0'] for z in v)
    return ret


def input_cv(d):
    k=3 if len(d['x'])<=72 else 5; f=folds(d['x'],k)
    return aggregate([predict(subset(d,np.flatnonzero(f!=j)),subset(d,np.flatnonzero(f==j))) for j in range(k)])


def anchor_split(train,test,anchor,target):
    x=train[:,anchor]; t=test[:,anchor]; y=train[:,target]; u=test[:,target]; rel=y-y.mean(1,keepdims=True); actual=u-u.mean(1,keepdims=True); avg=rel.mean(0)
    p1=ridge(x.mean(1,keepdims=True),rel,t.mean(1,keepdims=True)); p2=ridge(x,rel,t)
    sse=lambda p:float(np.sum((actual-p)**2)); score=lambda p:int(u[np.arange(len(u)),[argmax(z) for z in p]].sum())
    return dict(n=len(test),baseline=int(u[:,argmax(avg)].sum()),difficulty=score(p1),anchor=score(p2),ss0=sse(avg),ss1=sse(p1),ss2=sse(p2))


def anchors(d,test=None):
    y=d['y']; m=y.shape[1]; k=3 if len(y)<=72 else 5; f=folds(d['x'],k,True); r=RNG(603001); out=[]; partitions=[]
    for _ in range(8):
        order=r.shuffle(range(m)); a=sorted(order[:m//2]); t=sorted(order[m//2:]); v=[]
        if test is not None: v.append(anchor_split(y,test['y'],a,t))
        else:
            for j in range(k): v.append(anchor_split(y[f!=j],y[f==j],a,t))
        out.extend(v); partitions.append(dict(anchor=[d['actions'][i] for i in a],target=[d['actions'][i] for i in t],folds=v))
    s=lambda key:sum(x[key] for x in out)
    return dict(n_anchors=m//2,partitions=partitions,baseline=s('baseline')/s('n'),difficulty=s('difficulty')/s('n'),anchor=s('anchor')/s('n'),difficulty_relative_R2=1-s('ss1')/s('ss0'),anchor_relative_R2=1-s('ss2')/s('ss0'),anchor_vs_difficulty_R2=1-s('ss2')/s('ss1'))


def stability(a,b):
    if a['actions'][:25]!=b['actions'][:25]: raise ValueError('Bank A order differs')
    def stats(d):
        y=d['y'][:,:25]; m=y.mean(0); c=centered(y); cov=c.T@c/len(y); ix=np.tril_indices(25,-1)
        norm=np.sqrt(np.diag(cov)); cor=cov/np.outer(norm,norm)
        group=np.stack([y[[p['family']==f for p in d['x']]].mean(0)-m for f in FAMILIES]); group-=group.mean(1,keepdims=True)
        return [m,cov[ix],cor[ix],group.ravel()]
    return dict(zip(('global_action_accuracy_r','centered_action_covariance_r','centered_action_correlation_r','family_action_residual_r'),[float(np.corrcoef(x,y)[0,1]) for x,y in zip(stats(a),stats(b))]))


def selftest():
    y=np.array([[0,1,0,1],[1,0,1,0],[0,1,1,0],[1,0,0,1]])
    c=centered(y); assert np.allclose(c.sum(0),0) and np.allclose(c.sum(1),0)
    rng=RNG(10); z=y.copy()
    for _ in range(100): trade(z,rng)
    assert np.array_equal(y.sum(0),z.sum(0)) and np.array_equal(y.sum(1),z.sum(1))
    x=np.array([[0],[1],[2],[3]],float); p=ridge(x,np.tile([.2,.8],(4,1)),x)
    assert np.allclose(p,np.tile([.2,.8],(4,1)))
    xs=[dict(template_key='same' if i<2 else str(i),family=FAMILIES[i%6]) for i in range(12)]
    assert folds(xs,3)[0]==folds(xs,3)[1]
    assert argmax([1,1,0])==0
    print('5 CPU smoke checks passed.')


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',type=Path,default=Path('.')); ap.add_argument('--out',type=Path,default=Path('results/gate1r/consolidated_audit_v1/report.json')); ap.add_argument('--selftest',action='store_true'); a=ap.parse_args()
    if a.selftest: selftest(); return
    root=a.root.resolve(); out=root/a.out
    if not out.resolve().is_relative_to(root/'results/gate1r/consolidated_audit_v1') or out.exists(): raise ValueError('New report path required under results/gate1r/consolidated_audit_v1')
    ds=[load(root,s) for s in SPECS]; all_ids=[x['id'] for d in ds for x in d['x']]
    if len(set(all_ids))!=648 or sum(d['y'].size for d in ds)!=15240: raise ValueError('Unexpected corpus')
    d0,d1,b,c=ds; templates={p['template_key'] for p in d0['x']}; novel=subset(d1,[i for i,p in enumerate(d1['x']) if p['template_key'] not in templates])
    result=dict(stage='retrospective_exploratory_only',script_sha256=sha(__file__),source_hashes={d['name']:d['hashes'] for d in ds},unique_problems=648,fixed_cells=15240,matrices={})
    for d in ds:
        print('Analysing',d['name'],flush=True)
        result['matrices'][d['name']]=dict(descriptive=describe(d),geometry=geometry(d),input_cv=input_cv(d),anchor_cv=anchors(d))
    result['A_discovery_to_validation_input']=aggregate([predict(d0,d1)])
    result['A_discovery_to_validation_novel_templates']=aggregate([predict(d0,novel)])
    result['A_discovery_to_validation_anchor']=anchors(d0,d1)
    result['stability']={a['name']+'__'+b['name']:stability(a,b) for a,b in ((d0,d1),(d0,c),(d1,c))}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x') as f: json.dump(result,f,indent=2,allow_nan=False)
    print(out)

if __name__=='__main__': main()
