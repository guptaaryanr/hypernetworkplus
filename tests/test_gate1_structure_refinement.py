import importlib.util
from pathlib import Path
import unittest
import numpy as np

path=Path(__file__).resolve().parents[1]/"scripts/gate1_structure_refinement.py"
spec=importlib.util.spec_from_file_location("refinement",path)
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)

class StructuralRefinementTests(unittest.TestCase):
    def test_literals_and_answers_not_features(self):
        p={"output":"v1","nodes":[{"name":"v0","op":"+","args":[1,2]},
            {"name":"v1","op":"*","args":["v0",3]}],"answer":9}
        q={**p,"nodes":[{"name":"v0","op":"+","args":[101,21]},
            {"name":"v1","op":"*","args":["v0",302]}],"answer":-987,"difficulty":{"x":9}}
        self.assertEqual(r.structural_features(p),r.structural_features(q))
        self.assertAlmostEqual(r.kernel([r.structural_features(p)])[0,0],1)
    def test_grouped_fold_no_template_leakage(self):
        p=[{"family":"f","template_key":str(i//2)} for i in range(20)]
        folds=r.grouped_folds(p)
        self.assertEqual(sorted(sum(folds,[])),list(range(20)))
        for fold in folds:
            train=set(range(20))-set(fold)
            self.assertFalse({p[i]["template_key"] for i in fold}&{p[i]["template_key"] for i in train})
    def test_ridge_and_retrieval_on_known_structure(self):
        K=np.array([[1,1,0,0,1,0],[1,1,0,0,1,0],[0,0,1,1,0,1],
                    [0,0,1,1,0,1],[1,1,0,0,1,0],[0,0,1,1,0,1]],float)
        U=np.array([[1,0],[1,0],[0,1],[0,1],[1,0],[0,1]])
        p=[{"id":str(i),"family":"f"} for i in range(6)]
        self.assertEqual(r.ridge(U,K,[0,1,2,3],[4,5],1),[0,1])
        self.assertEqual(r.nearest(p,U,K,[0,1,2,3],[4,5],2),[0,1])
        self.assertEqual(r.comparison(p,U,[4,5],[0,1],[0,0])["delta_pp"],50.)

if __name__=="__main__":unittest.main()
