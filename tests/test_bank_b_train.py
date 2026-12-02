"""CPU-only tests, no pretrained model or CUDA."""
import copy
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from collections import Counter
import torch
from torch import nn
from safetensors.torch import save_file, load_file
from hypernetwork_plus.bank_b_train import (locked_schedule, FAMILIES, SPECIALISTS, ARMS, N,
    adapter_tensors, restore_factors, assert_disjoint, atomic_json, save_checkpoint, restore_checkpoint)
from hypernetwork_plus.bank_b_lora import attach

class BankBTrainingTests(unittest.TestCase):
    def test_balanced_shared_schedule(self):
        p=[{'id':f'{f}:{i}', 'family':f} for f in FAMILIES for i in range(N)]
        plan=locked_schedule(p)
        self.assertEqual(plan,locked_schedule(list(reversed(p))))
        self.assertEqual(set(plan),set(ARMS))
        self.assertEqual(sum(x['microsteps'] for x in plan.values()),7296)
        self.assertEqual(sum(x['updates'] for x in plan.values()),1824)
        self.assertEqual(plan['pooled_full']['epochs'],plan['pooled_total_matched']['epochs'])
        self.assertEqual(sum(plan[a]['trainable_parameters'] for a in SPECIALISTS),plan['pooled_total_matched']['trainable_parameters'])
        byid={x['id']:x['family'] for x in p}
        for e,whole in enumerate(plan['pooled_full']['epochs']):
            limited=plan['pooled_limited']['epochs'][e]
            self.assertEqual(Counter(byid[i] for i in limited),Counter({f:32 for f in FAMILIES}))
            self.assertEqual(limited,[x for x in whole if x in set(limited)])
            for f,arm in zip(FAMILIES,SPECIALISTS):
                self.assertEqual(plan[arm]['epochs'][e],[x for x in whole if byid[x]==f])
        for a in plan.values():
            self.assertEqual(Counter(a['epochs'][0]),Counter(a['epochs'][1]))
    def test_bad_schedule_rejected(self):
        with self.assertRaises(ValueError): locked_schedule([])
    def test_overlap_rejected(self):
        r={k:{q:0 for q in ('id','graph_key','expression_key')} for k in ('overlap_rows','within_duplicate_rows')}
        assert_disjoint(r)
        r['overlap_rows']['expression_key']=1
        with self.assertRaises(RuntimeError): assert_disjoint(r)
    def test_factor_roundtrip_and_restore(self):
        def lin(a,b): return nn.Linear(a,b,bias=False).requires_grad_(False)
        layer=SimpleNamespace(self_attn=SimpleNamespace(q_proj=lin(8,8),v_proj=lin(8,4)),mlp=SimpleNamespace(down_proj=lin(12,8)))
        original=layer.self_attn.q_proj
        x=torch.ones(1,8); baseline=original(x)
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'adapter.safetensors'
            with attach([layer],4,100) as a:
                with torch.no_grad():
                    for w in a.values(): w.B.fill_(1e-4)
                expect=layer.self_attn.q_proj(x).detach().clone()
                saved=adapter_tensors(a); save_file(saved,str(path))
                with torch.no_grad():
                    for w in a.values(): w.B.zero_()
                self.assertTrue(torch.equal(layer.self_attn.q_proj(x),baseline))
                restore_factors(a,load_file(str(path)))
                self.assertTrue(torch.equal(layer.self_attn.q_proj(x),expect))
                broken=copy.copy(saved); broken.pop(next(iter(broken)))
                with self.assertRaises(RuntimeError): restore_factors(a,broken)
            self.assertIs(layer.self_attn.q_proj,original)
            self.assertTrue(torch.equal(original(x),baseline))
    def test_checkpoint_optimizer_and_rng_roundtrip(self):
        def lin(a,b): return nn.Linear(a,b,bias=False).requires_grad_(False)
        layer=SimpleNamespace(self_attn=SimpleNamespace(q_proj=lin(8,8),v_proj=lin(8,4)),mlp=SimpleNamespace(down_proj=lin(12,8)))
        x=torch.ones(1,8)
        with tempfile.TemporaryDirectory() as t, attach([layer],4,100) as a:
            ps=[p for w in a.values() for p in (w.A,w.B)]
            opt=torch.optim.AdamW(ps,lr=2e-4,weight_decay=0.)
            def update():
                opt.zero_grad(set_to_none=True)
                y=layer.self_attn.q_proj(x).square().sum()
                y.backward(); opt.step()
            update()
            path=Path(t)/'checkpoint.pt'
            save_checkpoint(path,'fixture',4,a,opt,[{'update':1}],use_cuda=False)
            expect_rng=torch.rand(3); update(); expect=adapter_tensors(a)
            pos,records=restore_checkpoint(path,'fixture',a,opt,8,use_cuda=False)
            self.assertEqual((pos,records),(4,[{'update':1}]))
            self.assertTrue(torch.equal(torch.rand(3),expect_rng))
            update(); actual=adapter_tensors(a)
            for k in expect: self.assertTrue(torch.equal(expect[k],actual[k]))
            with self.assertRaises(RuntimeError): restore_checkpoint(path,'bad',a,opt,8,use_cuda=False)
    def test_atomic_json(self):
        import json
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'report.json'; atomic_json(p,{'a':1}); atomic_json(p,{'a':2})
            self.assertEqual(json.loads(p.read_text()),{'a':2})
            self.assertFalse(p.with_name('report.json.tmp').exists())

if __name__=='__main__': unittest.main()
