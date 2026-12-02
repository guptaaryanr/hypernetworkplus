"""CPU-only tests for Bank C bank design, reversible hooks, and exploratory policy analysis."""
import unittest
from collections import Counter
from types import SimpleNamespace
import torch
from hypernetwork_plus.gate1r.bankc import protocol as p
from hypernetwork_plus.gate1r.bankc import hooks

class Attention(torch.nn.Module):
    def forward(self,x): return x+1,'unchanged auxiliary return'

class MLP(torch.nn.Module):
    def forward(self,x): return x*2

class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__();self.self_attn=Attention();self.mlp=MLP()
    def forward(self,x):
        a,aux=self.self_attn(x)
        if aux!='unchanged auxiliary return':raise RuntimeError('Auxiliary changed')
        x=x+a;return x+self.mlp(x)

class Toy(torch.nn.Module):
    def __init__(self): super().__init__();self.layers=torch.nn.ModuleList(Layer() for _ in range(6))
    def forward(self,x):
        for layer in self.layers:x=layer(x)
        return x


def fixtures(mode):
    actions=p.bank();problems=[];rows=[]
    for f,fam in enumerate(p.FAMILIES):
        for i in range(p.PER_FAMILY):
            x=dict(id=f'{f}-{i}',family=fam,answer=100*f+i);problems.append(x)
            for a in actions:
                if mode=='no_effect':correct=i%2==0
                elif mode=='static':correct=(a['id']=='C_dense_0_m') or i%2==0
                elif mode=='selective':correct=(a['id']==f'C_dense_{f}_m') or i%2==0
                else:raise ValueError(mode)
                rows.append(dict(id=x['id'],family=fam,intervention_id=a['id'],correct=correct,strict_correct=correct,valid=True,hit_token_cap=False,seconds=5.,generated_tokens=64,cuda_peak_reserved_mib=3000))
    return problems,rows,actions

class BankDesignTests(unittest.TestCase):
    def test_roster_and_bounds(self):
        b=p.bank();self.assertEqual(len(b),49);self.assertEqual(Counter(a['group'] for a in b),{'A':25,'C_pair':12,'C_dense':12})
        self.assertEqual(len({tuple(a['gains']) for a in b}),49);self.assertEqual(b[0]['gains'],[1.]*6)
        for a in b:
            self.assertLessEqual(p.displacement(a),.250000001)
            count=sum(g!=1 for g in a['gains'])
            self.assertEqual(count,0 if a['id']=='null' else {'A':1,'C_pair':2,'C_dense':6}[a['group']])
        for g in ('C_pair','C_dense'):
            for k in range(6):self.assertAlmostEqual(sum(a['gains'][k]-1 for a in b if a['group']==g),0)

    def test_legacy_ids(self):
        ids=['null']+[f'{r}_{t}_{g:.2f}' for r,t in p.COORDS for g in (.75,.90,1.10,1.25)]
        self.assertEqual([a['id'] for a in p.bank()[:25]],ids)
        try: from hypernetwork_plus.bank import intervention_bank
        except ModuleNotFoundError: return
        self.assertEqual([a['id'] for a in intervention_bank()],ids)

    def test_layer_mapping(self):
        for n in (24,28):
            m=p.expected_layers(n)
            for t in ('attention','mlp'):
                self.assertEqual([i for r in ('early','middle','late') for i in m[f'{r}/{t}']],list(range(n)))

class HookTests(unittest.TestCase):
    def test_all_actions_and_reset(self):
        model=Toy();s=SimpleNamespace(layers=model.layers);x=torch.tensor([.125],dtype=torch.float32);base=model(x)
        for a in p.bank():
            with hooks.apply(s,a,audit=True) as stats:y=model(x)
            self.assertTrue(hooks.check_counts(stats,a,6))
            self.assertEqual(torch.equal(y,base),a['id']=='null')
            self.assertTrue(all(v['max_change']>0 for v in stats.values()))
            self.assertTrue(torch.equal(model(x),base))
        for l in model.layers:
            self.assertEqual(len(l.self_attn._forward_hooks)+len(l.mlp._forward_hooks),0)

    def test_identity_and_exception_cleanup(self):
        model=Toy();s=SimpleNamespace(layers=model.layers);x=torch.tensor([2.]);base=model(x)
        a=p.bank()[0]
        with hooks.apply(s,a,audit=True,identity_hooks=True) as stats:self.assertTrue(torch.equal(model(x),base))
        self.assertTrue(hooks.check_counts(stats,a,6,True));self.assertEqual(len(stats),6)
        with self.assertRaisesRegex(RuntimeError,'injected'):
            with hooks.apply(s,p.bank()[-1]):model(x);raise RuntimeError('injected')
        self.assertTrue(torch.equal(model(x),base))
        self.assertTrue(all(not l.self_attn._forward_hooks and not l.mlp._forward_hooks for l in model.layers))

class DecisionTests(unittest.TestCase):
    def test_eligibility(self):
        x,rows,_=fixtures('no_effect');null=[r.copy() for r in rows if r['intervention_id']=='null']
        self.assertTrue(p.eligibility(null,x)['eligible'])
        self.assertFalse(p.eligibility([{**r,'correct':True} for r in null],x)['eligible'])
        self.assertFalse(p.eligibility([{**r,'hit_token_cap':True} for r in null],x)['eligible'])

    def test_selection(self):
        e={a:{str(n):{'eligible':True} for n in p.LEVELS} for a in p.ALIASES}
        self.assertEqual(p.select(e)['nodes'],8);self.assertEqual(p.select(e)['primary'],'megascience15')
        e['megascience15']['8']['eligible']=False
        self.assertEqual(p.select(e)['nodes'],6)
        e['megascience15']['6']['eligible']=False
        self.assertEqual(p.select(e)['primary'],'smol17')
        for n in p.LEVELS:e['smol17'][str(n)]['eligible']=False
        self.assertEqual(p.select(e)['status'],'stop_no_eligible_backbone')

    def test_no_effect_static_and_selective(self):
        for mode,advance in [('no_effect',False),('static',False),('selective',True)]:
            x,r,b=fixtures(mode);v=p.analyze(x,r,b)
            self.assertEqual(v['advance_to_independent_validation'],advance,mode)
            for k in ('A_only','A_plus_C'):
                self.assertEqual(len(v['comparison'][k]['oof_rows']),72)
                self.assertEqual(len({z['id'] for z in v['comparison'][k]['oof_rows']}),72)
        self.assertAlmostEqual(v['comparison']['A_plus_C']['oof_family_accuracy'],1.)
        self.assertGreater(v['comparison']['A_plus_C']['oof_gain'],.03)

    def test_incomplete_duplicate(self):
        x,r,b=fixtures('no_effect')
        with self.assertRaises(ValueError):p.analyze(x,r[:-1],b)
        with self.assertRaises(ValueError):p.analyze(x,r+[r[0]],b)

if __name__=='__main__':unittest.main()
