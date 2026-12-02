import operator
import unittest
from collections import Counter
from hypernetwork_plus.problems import generate, render, DEVELOPMENT, HOLDOUT
from hypernetwork_plus.scoring import parse

# An independent recursive graph evaluator, using Python operators instead of the
# production iterative branch logic. This checks the generated reference answers.
OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "min": min, "max": max}

def reference(problem):
    nodes = {n["name"]: n for n in problem["nodes"]}
    seen = set()
    def walk(v):
        if isinstance(v, int): return v
        seen.add(v)
        n = nodes[v]
        value = OPS[n["op"]](
            *(walk(a) for a in n["args"])
        )
        p = problem["modulus"]
        return value if p is None else value % p
    ans = walk(problem["output"])
    return ans, seen


class GeneratorTests(unittest.TestCase):
    def test_graphs_and_splits(self):
        for n in (4,6,8):
            for p in (7,13,17):
                rows = generate(4000+n+p, n, p, 20)
                self.assertEqual(len(rows), 120)
                self.assertEqual(len({r["id"] for r in rows}), len(rows))
                self.assertEqual(Counter((r["topology"],r["regime"]) for r in rows), Counter({k:20 for k in DEVELOPMENT}))
                for r in rows:
                    self.assertNotIn((r["topology"],r["regime"]), HOLDOUT)
                    ans, ancestors = reference(r)
                    self.assertEqual(ans, r["answer"])
                    self.assertEqual(len(ancestors), n)
                    self.assertTrue(0 <= ans < p)
                    self.assertEqual(len(r["nodes"]), n)
                    refs = Counter(a for v in r["nodes"] for a in v["args"] if isinstance(a,str))
                    both = sum(all(isinstance(a,str) for a in v["args"]) for v in r["nodes"])
                    if r["topology"] == "chain":
                        self.assertEqual(both,0)
                        self.assertTrue(all(k==1 for k in refs.values()))
                    elif r["topology"] == "aggregation":
                        self.assertGreaterEqual(both,1)
                        self.assertTrue(all(k==1 for k in refs.values()))
                    else:
                        self.assertGreaterEqual(both,1)
                        self.assertGreaterEqual(max(refs.values()),2)
                    ops = Counter(v["op"] for v in r["nodes"])
                    self.assertEqual(ops["*"], int(r["regime"]=="multiplicative"))
                    self.assertEqual(ops["min"]+ops["max"], int(r["regime"]=="conditional"))

    def test_reproducibility_and_exclusion(self):
        a = generate(14,4,13,20)
        b = generate(14,4,13,20)
        self.assertEqual(a,b)
        c = generate(15,4,13,20,split="calibration_check",exclude=[x["id"] for x in a])
        self.assertFalse({x["id"] for x in a} & {x["id"] for x in c})

    def test_render_no_metadata(self):
        r = generate(16,4,13,1)[0]
        self.assertEqual(render(r), render({**r,"answer":-99,"family":"SECRET","id":"SECRET"}))
        self.assertNotIn("SECRET", render(r))

    def test_parser(self):
        self.assertEqual(parse("Some reasoning\nFINAL: 7",13),(7,"valid"))
        self.assertEqual(parse("FINAL: 13",13)[0],None)
        self.assertEqual(parse("7",13)[0],None)
        self.assertEqual(parse("FINAL: 3\nFINAL: 7",13)[0],None)
        self.assertEqual(parse("FINAL: 3\nMore text",13)[0],None)
        
    def test_integer_arithmetic(self):
        modular = generate(1001, 4, 13, 12)

        integer = generate(
            1001, 4, 13, 12,
            arithmetic="integer"
        )

        self.assertEqual(len(integer), 72)

        self.assertEqual(
            [r["nodes"] for r in modular],
            [r["nodes"] for r in integer]
        )

        self.assertEqual(
            [r["family"] for r in modular],
            [r["family"] for r in integer]
        )

        self.assertFalse(
            {r["id"] for r in modular}
            & {r["id"] for r in integer}
        )

        for r in integer:
            answer, ancestors = reference(r)

            self.assertEqual(r["answer"], answer)
            self.assertEqual(len(ancestors), 4)
            self.assertIsNone(r["modulus"])
            self.assertNotIn("modulo", render(r))

        self.assertEqual(
            parse("FINAL: -11", None),
            (-11, "valid")
        )

        self.assertEqual(
            parse("FINAL: 140", None),
            (140, "valid")
        )

        self.assertIsNone(
            parse("FINAL: -11", 13)[0]
        )
    
    def test_arithmetic_prompt_consistency(self):
        modular = generate(1001, 4, 13, 1)[0]

        integer = generate(
            1001, 4, 13, 1,
            arithmetic="integer"
        )[0]

        self.assertIn("modulo 13", render(modular))
        self.assertIn(
            "modulo 13",
            render(modular, style="guided")
        )

        self.assertNotIn("modulo", render(integer))

        with self.assertRaises(ValueError):
            render(integer, style="guided")

if __name__ == "__main__": unittest.main()
