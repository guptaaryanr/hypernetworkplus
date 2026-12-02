"""Gate 1F.2 offline structural refinement. No model imports, inference or training.

Reproduces the bounded two-selector exploratory analysis from the 192x25
committed discovery and validation matrices. Validation was already inspected;
no result from this script is confirmatory. NumPy is the sole dependency.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

GRIDS = {"knn": (16, 8, 4), "ridge": (10.0, 1.0, 0.1)}
FOLD_SEED = 83101
RANDOM_NEIGHBOUR_SEED = 83103
ASSOCIATION_SEEDS = (83104, 83105)
BOOTSTRAP_SEED = 91001
N_PERM = 999
N_RANDOM = 200
N_BOOT = 10000
PRIOR_COUNT = 8
MARGIN_PP = 3.0


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def group(indices, key):
    result = defaultdict(list)
    for i in indices:
        result[key(i)].append(i)
    return result


def load_split(data, run, stage):
    data, run = Path(data), Path(run)
    p = jsonl(data)
    complete = json.loads((run / "complete.json").read_text())
    meta = json.loads((run / "run.json").read_text())["config"]
    if (run / "QUARANTINE").exists() or not complete["complete"]:
        raise ValueError("Run incomplete or quarantined")
    if (len(p) != 192 or complete["n_results"] != 4800 or
            meta["data_sha256"] != sha(data) or any(x["split"] != stage for x in p)):
        raise ValueError("Wrong dataset or run")
    for name, key in (("correctness_matrix.csv", "matrix_sha256"),
                      ("response_matrix.csv", "response_matrix_sha256")):
        if sha(run / name) != complete[key]:
            raise ValueError(f"Hash mismatch: {name}")
    def read(name):
        with (run / name).open(newline="") as f:
            h, *rows = list(csv.reader(f))
        if len(rows) != len(p) or len(h) != 27 or h[:2] != ["id", "family"]:
            raise ValueError("Unexpected matrix dimensions")
        if any(r[:2] != [x["id"], x["family"]] or len(r) != 27 for r, x in zip(rows, p)):
            raise ValueError("Matrix row identity mismatch")
        return h[2:], np.array([[int(x) for x in r[2:]] for r in rows], dtype=int)
    ids, u = read("correctness_matrix.csv")
    rids, r = read("response_matrix.csv")
    if ids != rids or ids[0] != "null" or len(set(ids)) != 25:
        raise ValueError("Unexpected action bank")
    if not np.isin(u, [0, 1]).all() or not np.array_equal(r, u-u[:, :1]):
        raise ValueError("Inconsistent binary/response matrices")
    if sorted(Counter(x["family"] for x in p).values()) != [32]*6:
        raise ValueError("Unexpected family balance")
    sources = {str(f): sha(f) for f in (data, run/"complete.json", run/"run.json",
                                        run/"correctness_matrix.csv", run/"response_matrix.csv")}
    return p, u, ids, sources


def structural_features(p):
    """Five block-normalised count maps. Literal integers are only placeholders.

    Family labels are derived from operations and dependency graph, not numeric
    metadata. Node sequence is the supplied topological assignment order; this
    feature map is intentionally not invariant to all topological reorderings.
    """
    nodes = p["nodes"]
    lookup = {x["name"]: i for i,x in enumerate(nodes)}
    if len(lookup) != len(nodes):
        raise ValueError("Duplicate node name")
    out = lookup[p["output"]]
    depth, parents, children, fan = [], [[] for _ in nodes], [[] for _ in nodes], [0]*len(nodes)
    dist = [0]*len(nodes)
    op = [x["op"] for x in nodes]
    blocks = [Counter() for _ in range(5)]
    def add(b, k):
        blocks[b][k] += 1
    for i, node in enumerate(nodes):
        if len(node["args"]) != 2:
            raise ValueError("Expected binary operation")
        mx = 0
        for j,a in enumerate(node["args"]):
            if isinstance(a, str):
                q = lookup[a]
                if q >= i:
                    raise ValueError("Invalid topological order")
                role = str(j) if op[i] == "-" else "*"
                parents[i].append((q,role))
                children[q].append((i,role))
                fan[q] += 1
                mx = max(mx,depth[q])
        depth.append(mx+1)
    for i in reversed(range(len(nodes))):
        if i != out:
            if not children[i]:
                raise ValueError("Non-ancestor node")
            dist[i] = 1+max(dist[j] for j,_ in children[i])
    topology = "shared" if max(fan)>1 else "aggregation" if any(len(x)==2 for x in parents) else "chain"
    regime = "multiplicative" if "*" in op else "conditional" if any(x in ("min","max") for x in op) else "additive"
    family = f"{topology}/{regime}"
    for key,val in (("topology",topology),("regime",regime),("family",family)):
        if key in p and p[key] != val:
            raise ValueError(f"Inconsistent {key}")
    add(0,f"top:{topology}"); add(0,f"reg:{regime}"); add(0,f"fam:{family}")
    for i,node in enumerate(nodes):
        o,refs = op[i],len(parents[i])
        mask = ["R" if isinstance(a,str) else "L" for a in node["args"]]
        if o != "-": mask.sort()
        add(0,f"deg:{refs}:{fan[i]}"); add(0,f"depth:{depth[i]}"); add(0,f"outdist:{dist[i]}")
        add(1,f"op:{o}"); add(1,f"pos:{i}:{o}"); add(1,f"mask:{i}:{o}:{''.join(mask)}")
        if i>0: add(1,f"adj:{op[i-1]}:{o}")
        add(2,f"d:{o}:{depth[i]}"); add(2,f"r:{o}:{dist[i]}"); add(2,f"f:{o}:{fan[i]}"); add(2,f"arity:{o}:{refs}")
        for q,role in parents[i]:
            add(3,f"edge:{op[q]}:{o}:{role}"); add(3,f"skip:{i-q}:{op[q]}:{o}"); add(3,f"index:{q}:{i}")
        if len(parents[i])==2:
            pp = [op[q] for q,_ in parents[i]]
            if o!="-": pp.sort()
            add(3,f"join:{':'.join(pp)}:{o}")
    paths = [[] for _ in nodes]
    for i,node in enumerate(nodes):
        for j,a in enumerate(node["args"]):
            role = str(j) if op[i]=="-" else "*"
            suffix = f"{op[i]}{role}"
            if isinstance(a,str):
                paths[i].extend(s+">"+suffix for s in paths[lookup[a]])
            else:
                paths[i].append(suffix)
    for s in paths[out]: add(4,s)
    result=[]
    for b in blocks:
        norm=math.sqrt(sum(v*v for v in b.values()))
        result.append({k:v/norm for k,v in b.items()} if norm else {})
    return result


def kernel(features):
    # Sparse dot products in insertion order for reproducible tie resolution.
    return np.asarray([[sum(sum(v*b[j].get(k,0.0) for k,v in block.items())
                            for j,block in enumerate(a))/5
                        for b in features] for a in features],dtype=np.float64)


def fnv(s):
    h=2166136261
    for c in s:
        h=((h^ord(c))*16777619)&0xffffffff
    return h


class RNG:
    def __init__(self,seed): self.x=seed&0xffffffff
    def random(self):
        x=self.x
        x=(x^(x<<13))&0xffffffff
        x=(x^(x>>17))&0xffffffff
        x=(x^(x<<5))&0xffffffff
        self.x=x
        return x/4294967296
    def shuffle(self,a):
        a=list(a)
        for i in range(len(a)-1,0,-1):
            j=int(self.random()*(i+1))
            a[i],a[j]=a[j],a[i]
        return a


def grouped_folds(p,nfold=5):
    folds=[[] for _ in range(nfold)]
    template_families=group(range(len(p)),lambda i:p[i]["template_key"])
    if any(len({p[i]["family"] for i in g})!=1 for g in template_families.values()):
        raise ValueError("Canonical template crosses family")
    for _,indices in sorted(group(range(len(p)),lambda i:p[i]["family"]).items()):
        g=group(indices,lambda i:p[i]["template_key"])
        ordered=sorted(g.items(),key=lambda x:(-len(x[1]),fnv(f"{FOLD_SEED}|{x[0]}"),x[0]))
        counts=[0]*nfold
        for _,a in ordered:
            j=counts.index(min(counts)); folds[j].extend(a);counts[j]+=len(a)
    return folds


def argmax(x):
    # Canonical bank order with a numerical tie tolerance, same as original audit.
    best=0
    for j in range(1,len(x)):
        if x[j]>x[best]+1e-12: best=j
    return best


def nearest(p,U,K,train,test,k,random=None):
    prior=U[train].mean(axis=0); result=[]
    for i in test:
        candidates=[j for j in train if p[j]["family"]==p[i]["family"]]
        if random is not None: candidates=random.shuffle(candidates)
        else: candidates.sort(key=lambda j:(-K[i,j],p[j]["id"]))
        candidates=candidates[:k]
        score=(PRIOR_COUNT*prior+U[candidates].sum(axis=0))/(PRIOR_COUNT+len(candidates))
        result.append(argmax(score))
    return result


def ridge(U,K,train,test,penalty):
    a=K[np.ix_(train,train)]
    col=a.mean(axis=0); gm=col.mean(); mu=U[train].mean(axis=0)
    ac=a-col[:,None]-col[None,:]+gm
    coef=np.linalg.solve(ac+penalty*np.eye(len(train)),U[train]-mu)
    b=K[np.ix_(test,train)]
    bc=b-b.mean(axis=1,keepdims=True)-col+gm
    return [argmax(x) for x in mu+bc@coef]


def count(U,ix,actions):
    return int(sum(U[i,j] for i,j in zip(ix,actions)))


def comparison(p,U,ix,a,b,bootstrap=False):
    d=np.array([U[i,x]-U[i,y] for i,x,y in zip(ix,a,b)])
    wins,loss=int((d==1).sum()),int((d==-1).sum())
    ci=None
    if bootstrap:
        gs=list(group(range(len(ix)),lambda j:p[ix[j]]["family"]).values())
        r=RNG(BOOTSTRAP_SEED); values=[]
        for _ in range(N_BOOT):
            s=sum(int(d[g[int(r.random()*len(g))]]) for g in gs for _ in g)
            values.append(100*s/len(d))
        values.sort();ci=[values[250],values[9749]]
    return {"n":len(ix),"correct":count(U,ix,a),"base":count(U,ix,b),"wins":wins,"loss":loss,
            "delta_pp":100*(wins-loss)/len(ix),"ci95":ci}


def association(p,U,K,ix,seed):
    # One deterministic representative per canonical template, then within-family
    # permutation of complete response vectors. Remove row and action main effects.
    reps=[min(g,key=lambda i:p[i]["id"]) for g in group(ix,lambda i:p[i]["template_key"]).values()]
    per=[]
    for g in group(reps,lambda i:p[i]["family"]).values():
        u=U[g].astype(float); q=u-u.mean(axis=1,keepdims=True)-u.mean(axis=0)+u.mean()
        sim=q@q.T/u.shape[1]
        tr=np.triu_indices(len(g),1); x=K[np.ix_(g,g)][tr]; y=sim[tr]
        per.append((len(g),sim,tr,x-x.mean(),y-y.mean(),y.mean()))
    den=math.sqrt(sum(float(x@x) for _,_,_,x,_,_ in per)*sum(float(y@y) for _,_,_,_,y,_ in per))
    if not den: raise ValueError("No variation for association")
    def calc(perms):
        return sum(float(x@(sim[np.ix_(perm,perm)][tr]-ym)) for (_,sim,tr,x,_,ym),perm in zip(per,perms))/den
    obs=calc([list(range(n)) for n,*_ in per]); rng=RNG(seed)
    ge=sum(calc([rng.shuffle(range(n)) for n,*_ in per])>=obs-1e-12 for _ in range(N_PERM))
    return {"n":len(reps),"pairs":sum(len(x) for _,_,_,x,_,_ in per),"r":obs,"oneSidedPermutationP":(ge+1)/(N_PERM+1)}


def analyse(D,V,UD,UV,ids,lock):
    p=D+V; U=np.vstack((UD,UV));n=len(D);di=list(range(n));vi=list(range(n,len(p)))
    for key in ("id","graph_key","expression_key"):
        if len({x[key] for x in p})!=len(p): raise ValueError(f"Overlap: {key}")
    F=[structural_features(x) for x in p];K=kernel(F)
    folds=grouped_folds(D);base=[None]*n;family=[None]*n;regime=[None]*n
    cv={name:{k:[None]*n for k in grid} for name,grid in GRIDS.items()}
    def predict(name,tr,te,k):
        return nearest(p,U,K,tr,te,k) if name=="knn" else ridge(U,K,tr,te,k)
    for te in folds:
        ts=set(te);tr=[i for i in di if i not in ts]; st=argmax(U[tr].mean(axis=0))
        fm=group(tr,lambda i:p[i]["family"]);rg=group(tr,lambda i:p[i]["regime"])
        for i in te:
            base[i]=st;family[i]=argmax(U[fm[p[i]["family"]]].mean(axis=0));regime[i]=argmax(U[rg[p[i]["regime"]]].mean(axis=0))
        for name,grid in GRIDS.items():
            for k in grid:
                a=predict(name,tr,te,k)
                for i,j in zip(te,a):cv[name][k][i]=j
    static=argmax(UD.mean(axis=0));bv=[static]*len(vi)
    if lock["policies"]["static"]!=ids[static]: raise ValueError("Static lock mismatch")
    novel=[i for i in vi if p[i]["template_key"] not in {x["template_key"] for x in D}]
    results={}
    for name,grid in GRIDS.items():
        counts=[{"parameter":k,"correct":count(U,di,cv[name][k])} for k in grid]
        # Ordered from stronger to weaker regularisation. Python max keeps first tie.
        best=max(counts,key=lambda x:x["correct"]);k=best["parameter"];a=predict(name,di,vi,k)
        cv_cmp=comparison(p,U,di,cv[name][k],base)
        val_cmp=comparison(p,U,vi,a,bv,True)
        novel_cmp=comparison(p,U,novel,[a[i-n] for i in novel],[static]*len(novel))
        results[name]={"cv":counts,"selected":k,"cvComparison":cv_cmp,"validation":val_cmp,
            "novelTemplates":novel_cmp,"actions":dict(Counter(ids[j] for j in a)),
            "cv_actions":[{"id":p[i]["id"],"action":ids[cv[name][k][i]],"static":ids[base[i]]} for i in di],
            "validation_actions":[{"id":p[i]["id"],"action":ids[j],"static":ids[static]} for i,j in zip(vi,a)],
            "validationByFamily":{f:comparison(p,U,ix,[a[i-n] for i in ix],[static]*len(ix))
                for f,ix in group(vi,lambda i:p[i]["family"]).items()},
            "meets_dual_screen":bool(cv_cmp["delta_pp"]>=MARGIN_PP and val_cmp["delta_pp"]>=MARGIN_PP)}
    random=RNG(RANDOM_NEIGHBOUR_SEED)
    rs=sorted(count(U,vi,nearest(p,U,K,di,vi,results["knn"]["selected"],random)) for _ in range(N_RANDOM))
    return {"status":"EXPLORATORY DEVELOPMENT ONLY; no H1 confirmation",
        "dataset":{"discovery":n,"validation":len(vi),"novelTemplates":len(novel),"foldSizes":[len(x) for x in folds],
                   "templateGroups":len({x["template_key"] for x in D}),"featuresPerBlock":[len({k for b in F for k in b[j]}) for j in range(5)]},
        "static":ids[static],"cv":{"static":count(U,di,base),"family":count(U,di,family),"regime":count(U,di,regime)},
        "validation":{"static":count(U,vi,bv),
                      "family":count(U,vi,[ids.index(lock["policies"]["family"][p[i]["family"]]) for i in vi]),
                      "regime":count(U,vi,[ids.index(lock["policies"]["regime"][p[i]["regime"]]) for i in vi])},
        "association":{"discovery":association(p,U,K,di,ASSOCIATION_SEEDS[0]),"validation":association(p,U,K,vi,ASSOCIATION_SEEDS[1])},
        "results":results,"randomNeighbour":{"draws":N_RANDOM,"mean":sum(rs)/N_RANDOM,"range":[rs[4],rs[195]]},
        "screen":{"margin_pp":MARGIN_PP,"both_cv_and_validation":True,"confirmatory":False,
                  "note":"Conservative exploratory continuation screen; not a formal rejection test."}}


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--discovery-data",type=Path,default=Path("data/gate1/discovery.jsonl"))
    a.add_argument("--discovery-run",type=Path,default=Path("results/gate1/smol17_discovery"))
    a.add_argument("--validation-data",type=Path,default=Path("data/gate1/validation.jsonl"))
    a.add_argument("--validation-run",type=Path,default=Path("results/gate1/smol17_validation"))
    a.add_argument("--policies",type=Path,default=Path("configs/gate1_validation_policies.json"))
    a.add_argument("--out",type=Path,required=True)
    args=a.parse_args()
    D,UD,ids,sd=load_split(args.discovery_data,args.discovery_run,"discovery")
    V,UV,vids,sv=load_split(args.validation_data,args.validation_run,"validation")
    if ids!=vids: raise ValueError("Bank mismatch")
    lock=json.loads(args.policies.read_text())
    if ids!=[x["id"] for x in lock["bank"]]: raise ValueError("Policy bank mismatch")
    for f,h in lock["source_sha256"].items():
        if sha(f)!=h: raise ValueError(f"Discovery lock hash mismatch: {f}")
    report=analyse(D,V,UD,UV,ids,lock)
    report["source_sha256"]={**sd,**sv,str(args.policies):sha(args.policies),str(Path(__file__)):sha(__file__)}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x") as f:json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps({"cv":report["cv"],"association":report["association"],
        "selectors":{k:{"selected":v["selected"],"cv":v["cvComparison"],"validation":v["validation"],
                       "meets_dual_screen":v["meets_dual_screen"]} for k,v in report["results"].items()}},indent=2))

if __name__=="__main__": main()
