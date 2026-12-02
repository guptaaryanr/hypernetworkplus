import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import gate1_observability as o

class ObserverTests(unittest.TestCase):
    def test_projection(self):
        p=o.projection(31)
        self.assertEqual(p.shape,(31,16)); np.testing.assert_array_equal(p,o.projection(31))
        self.assertEqual(o.project(np.zeros(31),p).shape,(17,))
        self.assertTrue(np.isfinite(o.project(np.zeros(31),p)).all())
    def test_logits_and_contrast(self):
        l=np.arange(32,dtype=float); a,p=o.logit_features(l);b,q=o.logit_features(l+1e3)
        np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10);self.assertAlmostEqual(p.sum(),1.)
        self.assertAlmostEqual(o.contrast(l,l)[0],0.)
        self.assertAlmostEqual(o.contrast(l,l)[1],0.)
    def test_sensitivity(self):
        base={'context':[np.arange(1,9,dtype=float)]*6,'logits':np.linspace(-3,4,32)}
        x=o.sensitivity(base,base)
        self.assertEqual(x.shape,(18,));np.testing.assert_allclose(x,0.,atol=1e-12)
        other={'context':[2*v for v in base['context']],'logits':base['logits'][::-1]}
        self.assertTrue((o.sensitivity(base,other)[::2][:6]>0).all())
    def test_input_no_reference_required(self):
        p={'id':'example','nodes':[{'name':'v0','op':'+','args':[1,2]},{'name':'v1','op':'-','args':['v0',4]}],'output':'v1','family':'chain/conditional'}
        r={'embedding':[0.]*34,'confidence':[0.]*7,'hidden':[0.]*102,'sensitivity':np.arange(108).reshape(6,18).tolist()}
        a=o.blocks(p,r);b=o.blocks(dict(p,answer=999,difficulty={'max_abs_intermediate':9999}),r)
        self.assertEqual(a,b);np.testing.assert_allclose(np.asarray(a['pattern']).reshape(6,18).mean(0),0.)
        np.testing.assert_allclose(np.sort(np.asarray(a['shuffled_pattern']).reshape(6,18),axis=0),np.sort(np.asarray(a['pattern']).reshape(6,18),axis=0))
    def test_training_only_scaling(self):
        x=[{'q':[0.,1.]},{'q':[2.,1.]}]; t=[{'q':[100.,2.]}];a,b=o.design(x,t,['q'])
        np.testing.assert_allclose(a[:,0],[-1/np.sqrt(2),1/np.sqrt(2)])
        self.assertAlmostEqual(b[0,0],99/np.sqrt(2));self.assertTrue(np.isfinite(b).all())
    def test_dual_ridge_and_selector(self):
        # Generic inputs carry no signal. Hidden state perfectly distinguishes two actions.
        def row(i):
            return {k:([float(i%2)] if k=='hidden' else [0.]) for k in ('input','embedding','confidence','hidden','magnitude','pattern','shuffled_pattern')}
        x=[row(i) for i in range(40)];y=np.array([[1,0] if i%2==0 else [0,1] for i in range(40)])
        e=o.evaluate(x[:30],x[30:],y[:30],y[30:],['null','a']);self.assertEqual(e['static'],5);self.assertEqual(e['models']['hidden']['correct'],10)
        a=o.combine([e]);self.assertTrue(o.screen(a,a)['advance']);self.assertEqual(o.screen(a,a)['selected_for_future_fresh_test'],'hidden')
    def test_stop_rule(self):
        r={'n':100,'static':60,'null':50,'models':{m:{'correct':60,'relative_R2':.1,'sse':1.} for m in o.BLOCKS}}
        self.assertFalse(o.screen(r,r)['advance'])
        r['models']['fingerprint']={'correct':80,'relative_R2':-.1,'sse':.9};self.assertFalse(o.screen(r,r)['advance'])
    def test_validation_row(self):
        regs={'early':range(8),'middle':range(8,16),'late':range(16,24)}
        r=dict(embedding=[0.]*34,confidence=[0.]*7,hidden=[0.]*102,sensitivity=np.zeros((6,18)).tolist(),probe_ids=list(o.PROBES),hook_counts={k:{str(j):1 for j in regs[k.split('_')[0]]} for k in o.PROBES},base_forward_seconds=.1,passive_seconds=.2,observer_seconds=.9,peak_reserved_mib=3000,probe_forward_seconds=[.1]*6)
        o.validate_row(r);r['hook_counts'][o.PROBES[0]]={'100':1,**{str(i):1 for i in range(7)}}
        with self.assertRaises(ValueError):o.validate_row(r)

if __name__=='__main__':unittest.main()
