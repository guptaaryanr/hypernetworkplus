"""CPU tests for discovery policy fitting, fixed plans and paired evaluation."""
import unittest
import numpy as np
from hypernetwork_plus.bank import intervention_bank
from hypernetwork_plus.gate1_policies import NUMERIC, fit_policies, select, POLICIES
from hypernetwork_plus.gate1_validation import stage_plan, sensitivity_subset, FAMILIES
from hypernetwork_plus.gate1_validation_analysis import bootstrap_indices, contrast


def example(i,f):
    t,r=f.split('/')
    d={k: (i%7)+1 for k in NUMERIC}
    d.update(dependency_depth=3+i%3,special_op_position=None if r=='additive' else i%6,
             special_op_depth=None if r=='additive' else 1+i%5)
    return {'id':f'{f}:{i}','family':f,'regime':r,'topology':t,'difficulty':d}

class PolicyTests(unittest.TestCase):
    def test_policy_ties_and_known_structure(self):
        bank=intervention_bank(); ps=[example(i,f) for f in FAMILIES for i in range(32)]
        U=np.zeros((len(ps),len(bank)),dtype=int)
        for i,p in enumerate(ps): U[i,1 if p['regime']=='conditional' else 2]=1
        fitted=fit_policies(ps,U,bank); lock={'bank':bank,'policies':fitted}
        self.assertEqual(fitted['static'],bank[2]['id'])
        self.assertEqual(fitted['regime']['conditional'],bank[1]['id'])
        self.assertTrue(all(select(p,lock,'family')==select(p,lock,'regime') for p in ps))
        self.assertEqual(fit_policies(ps,np.zeros_like(U),bank)['static'],'null')
        for p in ps:
            self.assertTrue(all(select(p,lock,k) in {a['id'] for a in bank} for k in POLICIES))
        self.assertEqual(fit_policies(ps,U,bank),fitted)
        # Changing labels does not change numeric-only predictions.
        p=ps[0]
        self.assertEqual(select(p,lock,'numeric'),select({**p,'family':'fake','regime':'fake','topology':'fake'},lock,'numeric'))
        self.assertEqual(len(sensitivity_subset(ps)),96)
        self.assertEqual([x['id'] for x in sensitivity_subset(ps)],[x['id'] for x in sensitivity_subset(list(reversed(ps)))])
        subset,plan=stage_plan(ps,lock,'validation'); self.assertEqual(len(set(plan)),4800)
        subset,plan=stage_plan(ps,lock,'sensitivity')
        self.assertEqual(set(plan),{(p['id'],select(p,lock,k)) for p in subset for k in POLICIES})
        self.assertEqual(len(set(plan)),len(plan))
    def test_paired_bootstrap(self):
        ps=[example(i,f) for f in FAMILIES for i in range(32)]
        ix=bootstrap_indices(ps,draws=100,seed=1)
        self.assertEqual(ix.shape,(100,192))
        self.assertEqual(contrast(np.ones(192),np.zeros(192),ix)['delta_pp'],100)
        self.assertEqual(contrast(np.ones(192),np.ones(192),ix)['ci95_pp'],[0,0])
        a=np.zeros(192); a[0]=1
        self.assertAlmostEqual(contrast(a,np.zeros(192),ix)['delta_pp'],100/192)

if __name__=='__main__': unittest.main()
