from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from redraft_geometry_lab import cli


class CLIJSONContractTests(unittest.TestCase):
    def run_decoder(self, raw):
        # Real regular-file JSON decoding, without invoking plan validation
        # or any geometry/evaluation code.
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.json"
            source.write_text(raw, encoding="utf-8")
            stdout, stderr = io.StringIO(), io.StringIO()
            with (
                mock.patch.object(
                    cli, "validate_plan", return_value={"synthetic": True}
                ) as validate,
                redirect_stdout(stdout),
                redirect_stderr(stderr),
            ):
                code = cli.main(["validate-plan", str(source)])
            return code, stdout.getvalue(), stderr.getvalue(), validate

    def test_duplicate_keys_rejected_by_decoder_before_validation(self):
        for raw in (
            '{"fixture":"first","fixture":"second"}',
            '{"outer":{"fixture":"first","fixture":"second"}}',
        ):
            with self.subTest(raw=raw):
                code, stdout, stderr, validate = self.run_decoder(raw)
                self.assertEqual(code, 2)
                self.assertEqual(stdout, "")
                self.assertEqual(json.loads(stderr), {
                    "error": "ValidationError",
                    "message": "duplicate JSON key",
                })
                self.assertNotIn("first", stderr)
                self.assertNotIn("second", stderr)
                validate.assert_not_called()

    def test_unique_keys_reach_validator_with_decoded_input(self):
        code, stdout, stderr, validate = self.run_decoder(
            '{"outer":{"first":1,"second":2}}'
        )
        self.assertEqual(code, 0)
        self.assertEqual(stderr, "")
        self.assertEqual(json.loads(stdout), {"synthetic": True})
        validate.assert_called_once_with({"outer": {"first": 1, "second": 2}})
