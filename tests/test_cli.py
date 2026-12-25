from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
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

    def test_decoder_limits_are_safe_input_errors(self):
        from redraft_geometry_lab import cli

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.json"
            source.write_text("{}", encoding="utf-8")
            for error in (ValueError, RecursionError):
                with self.subTest(decoder_error=error.__name__):
                    stdout, stderr = io.StringIO(), io.StringIO()
                    with (
                        mock.patch.object(cli.json, "loads", side_effect=error("internal detail")),
                        redirect_stdout(stdout),
                        redirect_stderr(stderr),
                    ):
                        code = cli.main(["analyze", str(source)])
                    self.assertEqual(code, 2)
                    self.assertEqual(stdout.getvalue(), "")
                    self.assertEqual(json.loads(stderr.getvalue()), {
                        "error": "ValidationError",
                        "message": "input exceeds local JSON decoder limits",
                    })

    def test_unrelated_value_error_is_not_masked_as_decoder_limit(self):
        from redraft_geometry_lab import cli

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.json"
            source.write_text("{}", encoding="utf-8")
            with mock.patch.object(cli, "analyze", side_effect=ValueError("unrelated")):
                with self.assertRaisesRegex(ValueError, "unrelated"):
                    cli.main(["analyze", str(source)])


    def test_nonregular_input_directory_exit_two(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, "-m", "redraft_geometry_lab.cli", "validate-plan", directory], capture_output=True, text=True, timeout=5)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(result.stdout, "")
            self.assertEqual(json.loads(result.stderr), {
                "error": "ValidationError",
                "message": "input must be a regular local file",
            })

    @unittest.skipUnless(hasattr(os, "mkfifo"), "POSIX FIFO unavailable")
    def test_nonregular_input_fifo_exit_two_without_writer(self):
        with tempfile.TemporaryDirectory() as directory:
            fifo = Path(directory) / "fixture.fifo"
            os.mkfifo(fifo)
            result = subprocess.run([sys.executable, "-m", "redraft_geometry_lab.cli", "validate-plan", str(fifo)], capture_output=True, text=True, timeout=5)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(result.stdout, "")
            self.assertEqual(json.loads(result.stderr), {
                "error": "ValidationError",
                "message": "input must be a regular local file",
            })
            self.assertTrue(fifo.exists())

    @unittest.skipUnless(hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "nonblocking POSIX FIFO unavailable")
    def test_descriptor_validation_rejects_fifo_after_regular_preflight(self):
        from redraft_geometry_lab import cli

        with tempfile.TemporaryDirectory() as directory:
            fifo = Path(directory) / "fixture.fifo"
            regular = Path(directory) / "fixture.json"
            regular.write_text("{}", encoding="utf-8")
            os.mkfifo(fifo)
            preflight = os.stat(regular)
            real_open = os.open

            def guarded_open(path, flags):
                self.assertTrue(flags & os.O_NONBLOCK)
                return real_open(path, flags)

            with (
                mock.patch.object(cli.os, "stat", return_value=preflight),
                mock.patch.object(cli.os, "open", side_effect=guarded_open),
                mock.patch("builtins.open", side_effect=AssertionError("blocking open attempted")),
            ):
                with self.assertRaisesRegex(cli.ValidationError, "input must be a regular local file"):
                    cli.load(fifo)

    def test_missing_file_hides_path(self):
        p=subprocess.run([sys.executable,"-m","redraft_geometry_lab.cli","analyze","/unavailable/private-path"],capture_output=True,text=True,timeout=15)
        self.assertEqual(p.returncode,2)
        self.assertNotIn("private-path",p.stderr)

    def test_duplicate_json_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            f=Path(directory)/"x.json"; f.write_text('{"secret":"a","secret":"b"}')
            p=subprocess.run([sys.executable,"-m","redraft_geometry_lab.cli","analyze",str(f)],capture_output=True,text=True,timeout=15)
            self.assertEqual(p.returncode,2)
