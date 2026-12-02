"""CPU-only tests for B2 evaluation plumbing. No pretrained model load."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn

from hypernetwork_plus.bank_b_evaluate import (FIXED_IDS,B_IDS,ARMS,FAMILIES,STATIC_A,
    make_plan,swap_wrappers,expected_keys,counts_ok,matched_policy,fitted_choices,
    shuffle_control,export)
from hypernetwork_plus.bank_b_lora import LowRankLinear
from hypernetwork_plus.gate1_store import Ledger


def problems():
    return [{'id':str(i),'family':f} for i,f in enumerate(FAMILIES)]


class EvaluationTests(unittest.TestCase):
    def test_sparse_ridge_cells_and_order(self):
        ps=problems(); ridge={p['id']:STATIC_A for p in ps}
        ridge['0']='null'; ridge['1']='early_mlp_0.75'; ridge['2']='late_attention_1.25'
        plan=make_plan(ps,ridge)
        self.assertEqual(len(plan),len(ps)*len(FIXED_IDS)+2)
        self.assertEqual(len(plan),len(set(plan)))
        self.assertEqual(plan,make_plan(ps,ridge))
        for p in ps:
            self.assertEqual({a for i,a in plan if i==p['id']},set(FIXED_IDS)|{ridge[p['id']]})
        with self.assertRaises(ValueError): make_plan(ps,{})

    def test_cached_rank_wrapper_and_cleanup(self):
        base=nn.Linear(5,6,bias=False).requires_grad_(False)
        parent=nn.Module(); parent.proj=base
        wrappers={str(r):LowRankLinear(base,r,1).requires_grad_(False) for r in (1,2)}
        original=[('k',parent,'proj',base)]
        x=torch.ones(1,5); y=base(x)
        for w in wrappers.values():
            with torch.no_grad(): w.B.fill_(.5)
            with self.assertRaisesRegex(RuntimeError,'interrupt'):
                with swap_wrappers(original,{'k':w}) as counts:
                    self.assertIs(parent.proj,w)
                    self.assertFalse(torch.equal(y,parent.proj(x)))
                    self.assertEqual(counts,{'k':1})
                    raise RuntimeError('interrupt')
            self.assertIs(parent.proj,base)
            self.assertTrue(torch.equal(y,parent.proj(x)))
            self.assertEqual(len(w._forward_hooks),0)

    def test_executed_module_counts(self):
        self.assertEqual(len(expected_keys(ARMS[0])),72)
        self.assertTrue(counts_ok(ARMS[0],{k:13 for k in expected_keys(ARMS[0])},13))
        self.assertFalse(counts_ok(ARMS[0],{k:12 for k in expected_keys(ARMS[0])},13))
        self.assertTrue(counts_ok('null',{},13))
        self.assertEqual(expected_keys(STATIC_A),{str(i) for i in range(8,16)})
        self.assertFalse(counts_ok(STATIC_A,{},13))

    def test_mapping_is_bank_b_only(self):
        ps=problems(); U=np.zeros((len(ps),len(FIXED_IDS)),dtype=int)
        U[:,-1]=1  # A static intentionally excluded from the B-only selector.
        for i,p in enumerate(ps): U[i,B_IDS.index(matched_policy(p))]=1
        self.assertEqual(fitted_choices(ps,U),{p['family']:matched_policy(p) for p in ps})
        self.assertEqual(fitted_choices(ps,np.zeros_like(U)),{f:'null' for f in FAMILIES})

    def test_shuffle_marginal(self):
        ps=problems(); table={(p['id'],a):{'correct':a==matched_policy(p)} for p in ps for a in FIXED_IDS}
        a=[matched_policy(p) for p in ps]; s=shuffle_control(ps,table,a,draws=1000)
        self.assertEqual(sum(s['marginal'].values()),len(ps))
        self.assertEqual(s['marginal'],{a_i:1 for a_i in a})
        self.assertLess(abs(s['mean_accuracy']-1/6),.04)

    def test_complete_fixed_export_with_sparse_extra(self):
        ps=problems(); ridge={p['id']:'early_mlp_0.75' for p in ps}; plan=make_plan(ps,ridge)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp); l=Ledger(out/'ledger.sqlite3',{'test':True},plan)
            try:
                with self.assertRaises(RuntimeError): export(l,ps,plan,{},out)
                for i,(pid,aid) in enumerate(plan):
                    l.record(i,{'ordinal':i,'id':pid,'intervention_id':aid,'correct':aid=='null'},.01)
                export(l,ps,plan,{},out)
                import json,csv
                c=json.loads((out/'complete.json').read_text())
                self.assertEqual(c['n_results'],len(plan)); self.assertEqual(c['n_extra_ridge_cells'],len(ps))
                with (out/'correctness_matrix.csv').open(newline='') as f: rows=list(csv.reader(f))
                self.assertEqual(rows[0],['id','family',*FIXED_IDS])
                self.assertTrue(all(r[2:]==['1']+['0']*(len(FIXED_IDS)-1) for r in rows[1:]))
            finally: l.close()

if __name__=='__main__': unittest.main()
