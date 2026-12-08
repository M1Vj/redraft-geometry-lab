import copy
import json
import pathlib
import subprocess
import sys
import unittest
import numpy as np
from redraft_geometry_lab.geometry import analyze, compare_spaces
from redraft_geometry_lab.records import ValidationError

ROOT = pathlib.Path(__file__).resolve().parents[1]
class CrossEncoderSmokeTests(unittest.TestCase):
    def setUp(self):
        self.left=json.loads((ROOT/'examples/minilm-smoke-original.json').read_text())
        self.right=json.loads((ROOT/'examples/e5-smoke-original.json').read_text())
        self.receipt=json.loads((ROOT/'examples/e5-smoke-receipt.json').read_text())
    def test_real_shapes_and_alignment(self):
        self.assertEqual(np.shape(self.left['vectors']),(5,384))
        self.assertEqual(np.shape(self.right['vectors']),(5,768))
        actual=compare_spaces(self.left,self.right)
        for k,v in self.receipt['comparison'].items():
            if isinstance(v,float): self.assertAlmostEqual(actual[k],v,places=12)
            else: self.assertEqual(actual[k],v)
    def test_full_prefixed_coverage(self):
        c=self.right['coverage'];self.assertFalse(c['truncated'])
        self.assertEqual(c['expected_tokens'],sum(self.receipt['per_sentence_tokens_including_prefix_and_special_tokens']))
        self.assertEqual(c['expected_tokens'],c['covered_tokens'])
        self.assertEqual(self.receipt['input_prefix'],'query: ')
        self.assertLessEqual(max(self.receipt['per_sentence_tokens_including_prefix_and_special_tokens']),512)
    def test_misalignment_refused(self):
        other=copy.deepcopy(self.right);other['sentences'][0]['id']='wrong'
        with self.assertRaises(ValidationError):compare_spaces(self.left,other)
    def test_coordinate_permutation_invariance(self):
        other=copy.deepcopy(self.right);other['vectors']=np.array(other['vectors'])[:,::-1].tolist()
        a=compare_spaces(self.left,self.right);b=compare_spaces(self.left,other)
        self.assertAlmostEqual(a['distance_pearson'],b['distance_pearson'],places=12)
    def test_cli(self):
        p=subprocess.run([sys.executable,'-m','redraft_geometry_lab.cli','compare',str(ROOT/'examples/minilm-smoke-original.json'),str(ROOT/'examples/e5-smoke-original.json')],capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr);self.assertEqual(json.loads(p.stdout)['pairs'],10)
    def test_missing_artifacts_refused_before_import(self):
        import os, tempfile
        with tempfile.TemporaryDirectory() as d:
            real_d = os.path.realpath(d)
            p=subprocess.run([sys.executable,'-O',str(ROOT/'examples/run_e5_smoke.py'),'--model-dir',real_d,'--validate-artifacts-only'],capture_output=True,text=True)
        self.assertEqual(p.returncode,2);self.assertIn('inventory',p.stderr)
if __name__=='__main__':unittest.main()
