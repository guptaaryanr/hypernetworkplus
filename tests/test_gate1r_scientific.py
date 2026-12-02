import unittest
from collections import Counter
from fractions import Fraction
from hypernetwork_plus.gate1r import scientific_problems as s

class TestScience(unittest.TestCase):
    def test_reproducible_balanced(self):
        a=s.generate(); b=s.generate()
        self.assertEqual(a,b)
        self.assertEqual(len(a),64)
        self.assertEqual(len({r['id'] for r in a}),64)
        self.assertEqual(set(Counter(r['family'] for r in a).values()),{8})
    def test_reference_audit(self):
        for seed in range(100):
            for r in s.generate(seed,4):
                p=r['payload']; v=s.reference(p)
                self.assertTrue(s.independent_check(p,v))
                self.assertFalse(s.independent_check(p,[x+1 for x in v]))
                self.assertEqual(Fraction(r['answer']),v[p['target']])
    def test_hand_calculated(self):
        p=dict(n=2,g=[2,2],boundary=[0,6],source=[2,0],coupling=1,regime='equilibrium')
        self.assertEqual(s.reference(p),[Fraction(9,4),Fraction(19,4)])
        p=dict(n=2,g=[2,2],boundary=[4,8],source=[0,0],coupling=1,regime='transient',capacity=[8,8],initial=[0,0],dt=1,steps=2)
        self.assertEqual(s.reference(p),[Fraction(15,8),Fraction(27,8)])
    def test_numeric_scoring(self):
        for text,expected in [('FINAL: -2.25',Fraction(-9,4)),('work\nFINAL: 1/3',Fraction(1,3)),('FINAL: 2e-1',Fraction(1,5))]:
            self.assertEqual(s.parse_numeric(text)[0],expected)
        for text in ['', 'FINAL: nan','FINAL: 1/0','FINAL: 2 W','FINAL: 1\nFINAL: 2','FINAL: 2\nextra','FINAL: 3+4']:
            self.assertIsNone(s.parse_numeric(text)[0])
        self.assertTrue(s.correct(Fraction('0.333'), '1/3'))
        self.assertFalse(s.correct(Fraction('0.332'), '1/3'))
    def test_render(self):
        for r in s.generate():
            self.assertIn('FINAL:',s.render(r))
            self.assertNotIn(r['id'],s.render(r))

if __name__=='__main__': unittest.main()
