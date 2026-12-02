import tempfile
import unittest
from pathlib import Path
from hypernetwork_plus.gate1r.calibration import summarize, write_json, read_rows, write_rows

class TestCalibration(unittest.TestCase):
    def test_summary(self):
        rows=[dict(correct=True,valid=True,hit_token_cap=False,generated_tokens=20,seconds=2,cuda_peak_reserved_mib=3000),dict(correct=False,valid=False,hit_token_cap=True,generated_tokens=256,seconds=4,cuda_peak_reserved_mib=3100)]
        s=summarize(rows)
        self.assertEqual(s['accuracy'],.5)
        self.assertEqual(s['valid_rate'],.5)
        self.assertEqual(s['cap_rate'],.5)
        self.assertEqual(s['median_seconds'],3)
        self.assertEqual(s['peak_reserved_mib'],3100)
    def test_exclusive_writes(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'test.json'
            write_json(p,{'x':1})
            with self.assertRaises(FileExistsError): write_json(p,{'x':2})
            q=Path(d)/'test.jsonl'
            rows=[{'id':'one'},{'id':'two'}]
            write_rows(q,rows)
            self.assertEqual(read_rows(q),rows)
            with self.assertRaises(FileExistsError): write_rows(q,[])
