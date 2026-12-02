"""CPU tests; no Hugging Face weights, no CUDA or external downloads."""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from collections import Counter
from hypernetwork_plus.bank import intervention_bank, layer_map, apply_intervention, valid_hook_counts
from hypernetwork_plus.diagnostics import secondary_parse, score_diagnostics
from hypernetwork_plus.gate1_data import canonical_graph, expression_key, features, prepare, audit
from hypernetwork_plus.gate1_store import Ledger, schedule, matrix
from hypernetwork_plus.gate1_analysis import opportunity
from hypernetwork_plus.problems import generate, render


def example():
    return {"id":"fixture", "modulus":None, "family":"aggregation/additive", "regime":"additive",
            "output":"v2", "answer":5, "nodes":[
                {"name":"v0", "op":"+", "args":[1,2]},
                {"name":"v1", "op":"-", "args":[8,6]},
                {"name":"v2", "op":"+", "args":["v0","v1"]}]}

class DiagnosticsTests(unittest.TestCase):
    def test_secondary_is_not_primary(self):
        p=example()
        d=score_diagnostics(p,"v0 = 3\nv1 = 8 - 6 = 2\nv2 = 3 + 2 = 5")
        self.assertFalse(d["correct"])
        self.assertTrue(d["secondary_correct"])
        self.assertEqual(d["trace_correct_nodes"],3)
        self.assertEqual(d["secondary_source"],"last_output_assignment")
        self.assertEqual(secondary_parse("**FINAL: -3.**","v2",None),(-3,"relaxed_final"))
        self.assertIsNone(secondary_parse("FINAL: 5\nFINAL: 6","v2",None)[0])
        self.assertIsNone(secondary_parse("The answer might be 5","v2",None)[0])
        self.assertIsNone(secondary_parse("FINAL: -1","v2",13)[0])
        self.assertIsNone(secondary_parse("v2 = 3 + 2","v2",None)[0])
    def test_ambiguous_trace(self):
        d=score_diagnostics(example(),"v0 = 3\nv0 = 4\nv1 = 1\nv2 = 5\nFINAL: 5")
        self.assertTrue(d["correct"])
        self.assertEqual(d["trace_ambiguous_nodes"],["v0"])
        self.assertEqual(d["first_observed_wrong_node"],"v1")
        self.assertEqual(d["trace_correct_nodes"],1)

class DataTests(unittest.TestCase):
    def test_rename_order_commutativity(self):
        p=example()
        q={**p,"output":"out","nodes":[
            {"name":"b","op":"-","args":[8,6]},
            {"name":"a","op":"+","args":[2,1]},
            {"name":"out","op":"+","args":["b","a"]}]}
        self.assertEqual(canonical_graph(p),canonical_graph(q))
        self.assertEqual(canonical_graph(p,True),canonical_graph(q,True))
        self.assertEqual(expression_key(p),expression_key(q))
        self.assertEqual(features(p)["dependency_depth"],2)
        self.assertEqual(features(p)["max_abs_operand"],8)
        self.assertEqual(features(p)["answer_digits"],1)
    def test_signed_regrouping(self):
        p=example()
        q={**p,"nodes":[{"name":"v0","op":"+","args":[1,2]},
            {"name":"v1","op":"+","args":["v0",8]},
            {"name":"v2","op":"-","args":["v1",6]}]}
        self.assertNotEqual(canonical_graph(p),canonical_graph(q))
        self.assertEqual(expression_key(p),expression_key(q))
    def test_split_and_metadata_leak(self):
        old=generate(99001,6,13,2,arithmetic="integer")
        new=prepare(99002,"discovery",2,6,13,old)
        self.assertEqual(len(new),12)
        report=audit(new,old)
        for k in ("id","graph_key","expression_key"):
            self.assertEqual(report["overlap_rows"][k],0)
            self.assertEqual(report["within_duplicate_rows"][k],0)
        p=new[0]
        self.assertEqual(render(p,response="compact"),render({**p,"difficulty":{"answer":987654},"answer":987654},response="compact"))

class StoreTests(unittest.TestCase):
    def test_bank_schedule(self):
        bank=intervention_bank()
        self.assertEqual(len(bank),25)
        self.assertEqual(len({x["id"] for x in bank}),25)
        self.assertEqual(layer_map(24),{"early":list(range(8)),"middle":list(range(8,16)),"late":list(range(16,24))})
        p=[{"id":str(i),"family":"a"} for i in range(32)]
        plan=schedule(p,bank,42)
        self.assertEqual(plan,schedule(p,bank,42))
        self.assertEqual(len(set(plan)),800)
        for position in range(25):
            counts=Counter(plan[i][1] for i in range(position,len(plan),25))
            self.assertEqual(len(counts),25)
            self.assertLessEqual(max(counts.values())-min(counts.values()),1)
    def test_checkpoint_resume_and_matrix(self):
        ps=[{"id":"p","family":"a"}]
        bank=[{"id":"null"},{"id":"a"}]
        plan=schedule(ps,bank,4)
        cfg={"model":"fixture"}
        def result(i): return {"ordinal":i,"id":plan[i][0],"intervention_id":plan[i][1],"correct":plan[i][1]=="a"}
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"r.sqlite3"
            l=Ledger(path,cfg,plan)
            sess=l.add_session("start",{},1)
            l.record(0,result(0),1.0,sess,2.0)
            self.assertEqual(l.active_spent(),2.0)
            with self.assertRaises(ValueError): l.record(0,result(0),1.0)
            with self.assertRaises(RuntimeError): l.require_complete()
            l.close()
            l=Ledger(path,cfg,plan,resume=True)
            self.assertEqual(list(l.pending()),[1])
            l.record(1,result(1),1.0)
            l.require_complete()
            self.assertEqual(matrix(l.rows(),ps,bank),[[0,1]])
            l.close()
            with self.assertRaises(RuntimeError): Ledger(path,{"model":"changed"},plan,resume=True)
        with self.assertRaises(ValueError): matrix([result(0)],ps,bank)
        with self.assertRaises(ValueError): matrix([result(0),result(0)],ps,bank)
    def test_known_response_patterns(self):
        fam=["a","a","b","b"]
        null=opportunity([[1,1],[0,0],[1,1],[0,0]],fam)
        self.assertEqual(null["G_org_empirical"],0)
        global_=opportunity([[0,1]]*4,fam)
        self.assertEqual(global_["G_struct_empirical"],0)
        self.assertEqual(global_["G_within_empirical"],0)
        structure=opportunity([[1,0],[1,0],[0,1],[0,1]],fam)
        self.assertEqual(structure["G_struct_empirical"],.5)
        self.assertEqual(structure["G_within_empirical"],0)
        instance=opportunity([[1,0],[0,1],[1,0],[0,1]],fam)
        self.assertEqual(instance["G_struct_empirical"],0)
        self.assertEqual(instance["G_within_empirical"],.5)

class HookTests(unittest.TestCase):
    def test_cpu_attention_mlp_and_exception_cleanup(self):
        import torch
        from torch import nn
        class Attention(nn.Module):
            def forward(self,x): return (x*2,"aux")
        class MLP(nn.Module):
            def forward(self,x): return x*3
        layers=[SimpleNamespace(self_attn=Attention(),mlp=MLP()) for _ in range(6)]
        solver=SimpleNamespace(layers=layers)
        x=torch.tensor([1.,2.])
        for a in intervention_bank()[1:]:
            indices=layer_map(6)[a["region"]]
            with self.assertRaisesRegex(RuntimeError,"intentional"):
                with apply_intervention(solver,a,audit=True) as stats:
                    for i in range(6):
                        attn,aux=layers[i].self_attn(x)
                        mlp=layers[i].mlp(x)
                        self.assertEqual(aux,"aux")
                        self.assertTrue(torch.equal(attn,x*2*(a["gain"] if i in indices and a["target"]=="attention" else 1.0)))
                        self.assertTrue(torch.equal(mlp,x*3*(a["gain"] if i in indices and a["target"]=="mlp" else 1.0)))
                    self.assertTrue(valid_hook_counts(stats,indices))
                    raise RuntimeError("intentional")
            for layer in layers:
                self.assertTrue(torch.equal(layer.self_attn(x)[0],x*2))
                self.assertTrue(torch.equal(layer.mlp(x),x*3))
        with apply_intervention(solver,intervention_bank()[0]) as stats:
            self.assertTrue(valid_hook_counts(stats,[]))

if __name__ == "__main__": unittest.main()
