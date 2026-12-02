"""Local synthetic CPU unit tests. No pretrained models or GPU required."""
import unittest
from types import SimpleNamespace
import torch
from torch import nn
from hypernetwork_plus.bank_b_lora import LowRankLinear, attach, trainables, param_count, project_all, RELATIVE_CAP
from hypernetwork_plus.bank_b_pilot import target_text, encode

class BankBTests(unittest.TestCase):
    def test_zero_update_and_gradient_isolation(self):
        base=nn.Linear(9,7,bias=False).requires_grad_(False)
        adapter=LowRankLinear(base,4,123)
        x=torch.randn(2,9)
        baseline=base(x).detach().clone()
        self.assertTrue(torch.equal(adapter(x),baseline))
        adapter(x).square().mean().backward()
        self.assertIsNone(base.weight.grad)
        self.assertIsNotNone(adapter.A.grad)
        self.assertGreater(float(adapter.B.grad.abs().sum()),0)
        with torch.no_grad(): adapter.B.add_(0.1)
        self.assertFalse(torch.equal(adapter(x),baseline))
        adapter.enabled=False
        self.assertTrue(torch.equal(adapter(x),baseline))

    def test_projection_norm_matches_dense_reference(self):
        base=nn.Linear(9,7,bias=False).requires_grad_(False)
        adapter=LowRankLinear(base,4,123)
        with torch.no_grad(): adapter.B.fill_(5.0)
        dense=float(torch.linalg.vector_norm(adapter.B@adapter.A)/torch.linalg.vector_norm(base.weight))
        self.assertAlmostEqual(adapter.relative_norm(),dense,places=5)
        result=project_all({'fixture':adapter})
        self.assertEqual(result['clipped_modules'],1)
        self.assertLessEqual(adapter.relative_norm(),RELATIVE_CAP)
        self.assertAlmostEqual(adapter.relative_norm(),RELATIVE_CAP,places=6)

    def test_attach_and_exception_restoration(self):
        a=SimpleNamespace(q_proj=nn.Linear(8,8),v_proj=nn.Linear(8,4))
        m=SimpleNamespace(down_proj=nn.Linear(12,8))
        layer=SimpleNamespace(self_attn=a,mlp=m)
        original=(a.q_proj,a.v_proj,m.down_proj)
        for mod in original: mod.requires_grad_(False)
        with self.assertRaisesRegex(RuntimeError,'intentional'):
            with attach([layer],4,123) as adapters:
                self.assertEqual(param_count(adapters),4*(16+12+20))
                self.assertEqual(len(trainables(adapters)),6)
                self.assertIsInstance(a.q_proj,LowRankLinear)
                raise RuntimeError('intentional')
        self.assertEqual((a.q_proj,a.v_proj,m.down_proj),original)

    def test_target_and_mask(self):
        p={'modulus':None,'nodes':[{'name':'v0','op':'-','args':[2,5]}, {'name':'v1','op':'+','args':['v0',4]}], 'output':'v1','answer':1}
        self.assertEqual(target_text(p),'v0 = -3\nv1 = 1\nFINAL: 1')
        s=SimpleNamespace(device='cpu',eos=2,inputs=lambda x:{'input_ids':torch.tensor([[10,11,12]])},tokenizer=lambda x,**k:{'input_ids':[20,21]})
        x,y,np,nt=encode(s,p)
        self.assertEqual(x.tolist(),[[10,11,12,20,21,2]])
        self.assertEqual(y.tolist(),[[-100,-100,-100,20,21,2]])
        self.assertEqual((np,nt),(3,3))
        with self.assertRaises(ValueError): target_text({**p,'answer':999})

if __name__=='__main__': unittest.main()
