import unittest
from fractions import Fraction as F
from hypernetwork_plus.gate1r import scientific_problems as science
from hypernetwork_plus.gate1r.recalibration import protocol as p


class RecalibrationTests(unittest.TestCase):
    def test_terminal_formats(self):
        for text, expected in [
            ('working\nFINAL: -12', F(-12)),
            ('answer\n**Final Answer:** 3.125', F(25,8)),
            (r'The final answer is $\boxed{0}$.', F(0)),
            ('\\[\n\\boxed{\\frac{10}{3}}\n\\]',F(10,3)),
            (r'\boxed{-\dfrac{2}{7}}',F(-2,7)),
            ('−5',F(-5)),
        ]:
            with self.subTest(text=text): self.assertEqual(p.parse(text,'science')[0],expected)

    def test_no_guesses_or_conflicts(self):
        for text in ['x=4', 'FINAL: 1/0', 'FINAL: 1+2', 'FINAL: 2\nFINAL: 3', r'\boxed{1} and \boxed{2}', r'\boxed{2} followed by more text', 'FINAL: 3\n'+r'\boxed{2}', r'\boxed{4', 'FINAL: 3\nunfinished']:
            with self.subTest(text=text): self.assertIsNone(p.parse(text,'science')[0])
        self.assertIsNone(p.parse('FINAL: 1/2','arithmetic')[0])

    def test_rounding(self):
        row={'kind':'science','answer':'10/3'}
        self.assertTrue(p.correct(F('3.333'),row)); self.assertFalse(p.correct(F('3.33'),row))
        self.assertTrue(p.correct(F(10,3),row))

    def test_eos(self):
        class Tok:
            all_special_ids=[151643,151645]
            def convert_tokens_to_ids(self,x):return 151645
        t=Tok()
        self.assertEqual(p.eos_ids(151643,'qwen2',t),[151643,151645])
        self.assertEqual(p.eos_ids([151645,151643],'qwen2',t),[151645,151643])
        self.assertEqual(p.eos_ids(2,'llama',t),[2])
        t.all_special_ids=[]
        with self.assertRaises(RuntimeError):p.eos_ids(151643,'qwen2',t)

    def test_sample_and_plan(self):
        rows=science.generate(410002,8)
        rows += [{'id':f'a{i:03d}', 'family':f'a{i//8}', 'kind':'arithmetic'} for i in range(48)]
        picked=p.select_rows(rows)
        self.assertEqual(picked,p.select_rows(list(reversed(rows))))
        self.assertEqual(len(picked),28)
        self.assertEqual(sum(len(p.conditions(x)) for x in picked),72)
        self.assertEqual(len({x['family'] for x in picked}),14)

    def test_equations(self):
        for row in science.generate(410002,8):
            x=row['payload'];s=p.equations(row)
            self.assertIn(f"exactly {x['n']} internal nodes",s)
            self.assertIn(f"Find x{x['target']+1}",s)
            self.assertTrue(s.endswith(science.render(row).splitlines()[-1]))
            for i in range(x['n']):
                self.assertIn(f"F{i+1} = {x['source'][i]} + {x['g'][i]}*({x['boundary'][i]} - x{i+1})",s)
            if x['n']==1:self.assertNotIn('x2',s)
            if x['regime']=='transient':self.assertIn('simultaneous forward Euler updates',s)

if __name__=='__main__':unittest.main()
