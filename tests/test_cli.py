import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from helpers import record,plan

class CLITests(unittest.TestCase):
    def run_cli(self, command, value, other=None):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"input.json"
            path.write_text(json.dumps(value),encoding="utf-8")
            args=[sys.executable,"-m","redraft_geometry_lab.cli",command,str(path)]
            if other is not None:
                second=Path(directory)/"other.json"; second.write_text(json.dumps(other)); args.append(str(second))
            return subprocess.run(args,capture_output=True,text=True,timeout=15)

    def test_analyze_real_process(self):
        result=self.run_cli("analyze",record())
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(json.loads(result.stdout)["units"],5)
        self.assertNotIn("vectors",json.loads(result.stdout))

    def test_compare_real_process(self):
        result=self.run_cli("compare",record(),record())
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertAlmostEqual(json.loads(result.stdout)["distance_pearson"],1)

    def test_plan_real_process(self):
        for command in ["validate-plan","prompt"]:
            result=self.run_cli(command,plan())
            self.assertEqual(result.returncode,0,result.stderr)
            json.loads(result.stdout)

    def test_split_and_bootstrap_real_process(self):
        rows=[{"id":str(i),"source_family":str(i),"baseline":0,"candidate":1} for i in range(4)]
        for command in ["split","bootstrap"]:
            result=self.run_cli(command,rows)
            self.assertEqual(result.returncode,0,result.stderr)

    def test_invalid_input_exit_two(self):
        for value in [None,[],{},dict(record(),vectors=[[float("nan"),1]]*5)]:
            result=self.run_cli("analyze",value)
            self.assertEqual(result.returncode,2,result.stderr)
            self.assertEqual(result.stdout,"")
            self.assertNotIn("Traceback",result.stderr)

    def test_missing_file_hides_path(self):
        p=subprocess.run([sys.executable,"-m","redraft_geometry_lab.cli","analyze","/unavailable/private-path"],capture_output=True,text=True,timeout=15)
        self.assertEqual(p.returncode,2)
        self.assertNotIn("private-path",p.stderr)

    def test_duplicate_json_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            f=Path(directory)/"x.json"; f.write_text('{"secret":"a","secret":"b"}')
            p=subprocess.run([sys.executable,"-m","redraft_geometry_lab.cli","analyze",str(f)],capture_output=True,text=True,timeout=15)
            self.assertEqual(p.returncode,2)
