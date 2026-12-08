"""Synthetic hashing checks. These never load or download model artifacts."""

import ast
import hashlib
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "artifact_hashes_under_test", ROOT / "examples" / "_artifact_hashes.py"
)
HASHES = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(HASHES)


class SyntheticPath:
    def __init__(self, source):
        self.source = source

    def open(self, mode):
        if mode != "rb":
            raise AssertionError("hashing must read binary bytes")
        return self.source


class GuardedReader(io.BytesIO):
    def __init__(self, payload, short_read=None):
        super().__init__(payload)
        self.short_read = short_read
        self.requests = []

    def read(self, size=-1):
        if not 0 < size <= HASHES.HASH_CHUNK_BYTES:
            raise AssertionError("unbounded artifact read")
        self.requests.append(size)
        return super().read(min(size, self.short_read) if self.short_read else size)


class ArtifactHashTests(unittest.TestCase):
    def test_known_digest_and_chunk_boundaries(self):
        chunk = HASHES.HASH_CHUNK_BYTES
        for size in (0, 1, chunk - 1, chunk, chunk + 1, 3 * chunk + 17):
            with self.subTest(size=size):
                payload = (bytes(range(256)) * ((size + 255) // 256))[:size]
                source = GuardedReader(payload)
                self.assertEqual(HASHES.sha256_file(SyntheticPath(source)),
                                 hashlib.sha256(payload).hexdigest())
                self.assertTrue(source.closed)
                self.assertGreater(len(source.requests), 0)

    def test_short_reads_do_not_end_the_hash_early(self):
        payload = b"synthetic artifact\0\xff" * 100
        source = GuardedReader(payload, short_read=7)
        self.assertEqual(HASHES.sha256_file(SyntheticPath(source)),
                         hashlib.sha256(payload).hexdigest())
        self.assertTrue(source.closed)

    def test_read_error_propagates_and_closes_file(self):
        class FailingReader(GuardedReader):
            def read(self, size=-1):
                if self.requests:
                    raise OSError("synthetic read failure")
                return super().read(size)

        source = FailingReader(b"x" * (HASHES.HASH_CHUNK_BYTES + 1))
        with self.assertRaisesRegex(OSError, "synthetic read failure"):
            HASHES.sha256_file(SyntheticPath(source))
        self.assertTrue(source.closed)

    def test_real_binary_file_and_missing_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "fixture.bin"
            payload = bytes(range(256)) * 37
            path.write_bytes(payload)
            self.assertEqual(HASHES.sha256_file(path), hashlib.sha256(payload).hexdigest())
            with self.assertRaises(FileNotFoundError):
                HASHES.sha256_file(Path(d) / "missing")


class ArtifactValidationIntegrationTests(unittest.TestCase):
    """Run actual validators with only their pinned manifest replaced by a tiny fixture."""

    def run_validator(self, script_name, change=None, optimized=False):
        with tempfile.TemporaryDirectory() as d:
            root = Path(os.path.realpath(d))
            model = root / "model"
            model.mkdir()
            payloads = {"config.json": b"{}\n", "model.safetensors": b"not model weights\0\xff" * 200}
            if script_name == "run_minilm_smoke.py":
                payloads["1_Pooling/config.json"] = b"{}\n"
            manifest = {}
            for name, payload in payloads.items():
                path = model / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
                manifest[name] = {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}

            # Do not relax production manifests or add an override flag. This temporary
            # copy changes only the constant, leaving the real validation control flow.
            tree = ast.parse((ROOT / "examples" / script_name).read_text())
            assignments = [node for node in tree.body if isinstance(node, ast.Assign)
                           and any(isinstance(target, ast.Name) and target.id == "EXPECTED_FILES"
                                   for target in node.targets)]
            self.assertEqual(len(assignments), 1)
            assignments[0].value = ast.parse(repr(manifest), mode="eval").body
            driver = root / script_name
            driver.write_text(ast.unparse(ast.fix_missing_locations(tree)))
            if change:
                change(model)

            # Reject third-party imports and whole-file artifact reads in this subprocess.
            # The core package is not imported by validate-artifacts-only either.
            (root / "sitecustomize.py").write_text(
                "import builtins, pathlib\n"
                "original_import = builtins.__import__\n"
                "def guarded_import(name, *args, **kwargs):\n"
                "    if name.split('.')[0] in {'torch', 'transformers', 'numpy', 'redraft_geometry_lab'}:\n"
                "        raise AssertionError('model/library import attempted')\n"
                "    return original_import(name, *args, **kwargs)\n"
                "builtins.__import__ = guarded_import\n"
                "def reject_read_bytes(self):\n"
                "    raise AssertionError('whole-file read attempted')\n"
                "pathlib.Path.read_bytes = reject_read_bytes\n"
            )
            env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(root), str(ROOT / "examples"))))
            cmd = [sys.executable] + (["-O"] if optimized else []) + [str(driver), "--model-dir", str(model), "--validate-artifacts-only"]
            return subprocess.run(cmd, cwd=root, env=env, text=True, capture_output=True, timeout=20)

    def test_complete_validation_without_whole_file_reads_or_ml_imports(self):
        for name in ("run_e5_smoke.py", "run_minilm_smoke.py"):
            for optimized in (False, True):
                with self.subTest(script=name, optimized=optimized):
                    result = self.run_validator(name, optimized=optimized)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("no model loaded", result.stdout)

    def test_documented_script_entrypoints_find_the_sibling_helper(self):
        with tempfile.TemporaryDirectory() as d:
            real_d = os.path.realpath(d)
            env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
            for name in ("run_e5_smoke.py", "run_minilm_smoke.py"):
                with self.subTest(script=name):
                    result = subprocess.run(
                        [sys.executable, "-S", str(ROOT / "examples" / name),
                         "--model-dir", real_d, "--validate-artifacts-only"],
                        cwd=real_d, env=env, text=True, capture_output=True, timeout=20,
                    )
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn("inventory", result.stderr)
                    self.assertNotIn("Traceback", result.stderr)

    def test_minilm_receipt_uses_identical_streamed_hashes(self):
        tree = ast.parse((ROOT / "examples" / "run_minilm_smoke.py").read_text())
        assignments = [node for node in tree.body if isinstance(node, ast.Assign)
                       and any(isinstance(target, ast.Name) and target.id == "manifest"
                               for target in node.targets)]
        self.assertEqual(len(assignments), 1)
        expression = compile(ast.Expression(assignments[0].value), "receipt manifest", "eval")
        with tempfile.TemporaryDirectory() as d:
            model = Path(d)
            payloads = {"config.json": b"{}\n", "model.safetensors": b"x" * (2 * HASHES.HASH_CHUNK_BYTES + 17)}
            for name, payload in payloads.items():
                (model / name).write_bytes(payload)
            expected = {name: {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
                        for name, payload in payloads.items()}
            with mock.patch.object(Path, "read_bytes", side_effect=AssertionError("whole-file read")):
                actual = eval(expression, {"model_dir": model, "sha256_file": HASHES.sha256_file,
                                           "hashlib": hashlib})
            self.assertEqual(actual, expected)

    def test_corruption_size_and_inventory_are_still_refused(self):
        def corrupt(model):
            path = model / "config.json"
            path.write_bytes(b"[]\n")

        changes = (
            (corrupt, "pinned artifact mismatch"),
            (lambda model: (model / "config.json").write_bytes(b"longer"), "pinned artifact mismatch"),
            (lambda model: (model / "extra.bin").write_bytes(b"x"), "inventory"),
            (lambda model: (model / "config.json").unlink(), "inventory"),
            (lambda model: (model / "unexpected").mkdir(), "unexpected model directory"),
        )
        for name in ("run_e5_smoke.py", "run_minilm_smoke.py"):
            for change, expected in changes:
                with self.subTest(script=name, diagnostic=expected):
                    result = self.run_validator(name, change)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn(expected, result.stderr)
                    self.assertNotIn("Traceback", result.stderr)

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks are unavailable")
    def test_symlink_guard_is_unchanged(self):
        def add_link(model):
            (model / "linked").symlink_to(model / "config.json")

        for name in ("run_e5_smoke.py", "run_minilm_smoke.py"):
            with self.subTest(script=name):
                result = self.run_validator(name, add_link)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("symlinks", result.stderr)


if __name__ == "__main__":
    unittest.main()
