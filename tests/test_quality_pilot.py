"""All tests use stdlib/fakes: no network, weights, torch, or GPU required."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

RUNNER = Path(__file__).resolve().parents[1] / 'experiments' / 'quality_pilot.py'
spec = importlib.util.spec_from_file_location('quality_pilot', RUNNER)
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


class FakeBackend:
    def __init__(self, fail_at=None, interrupt_at=None):
        self.calls = 0
        self.fail_at = fail_at
        self.interrupt_at = interrupt_at
    def preflight(self, manifest):
        return {'test_double': True, 'model_loaded': False}
    def generate(self, prompt):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError('invented backend error')
        if self.calls == self.interrupt_at:
            raise KeyboardInterrupt()
        return {'output': 'TEST DOUBLE ONLY', 'generated_tokens': 3, 'input_tokens': 50}


class QualityPilotTests(unittest.TestCase):
    def setUp(self):
        self.fixture = pilot.load_fixture()
        self.manifest = pilot.make_manifest(self.fixture)

    def test_four_sources_eight_equal_budget_records(self):
        self.assertEqual(len(self.manifest['intended']), 8)
        self.assertEqual(self.manifest['settings']['max_new_tokens'], 512)
        self.assertFalse(self.manifest['settings']['retry'])
        self.assertEqual({x['arm'] for x in self.manifest['intended']}, set(pilot.ARMS))
        self.assertEqual(len({x['id'] for x in self.manifest['intended']}), 8)
        self.assertTrue(all(x['output'] is None for x in self.manifest['intended']))

    def test_source_and_prompt_hashes_match(self):
        for x in self.manifest['intended']:
            self.assertEqual(x['prompt_sha256'], pilot.digest(x['prompt']))
            self.assertIn(x['source_sha256'], [r['source_sha256'] for r in self.fixture['sources']])

    def test_intervention_is_supplied_ledger_not_extra_generation(self):
        source = self.fixture['sources'][0]
        ordinary, preservation = [pilot.make_prompt(source, a) for a in pilot.ARMS]
        self.assertNotIn('CLAIM LEDGER:', ordinary)
        self.assertIn('CLAIM LEDGER:', preservation)
        self.assertTrue(ordinary.endswith(source['source']) and preservation.endswith(source['source']))
        with self.assertRaises(ValueError):
            pilot.make_prompt(source, 'third-arm')

    def test_fixture_mutations_rejected(self):
        mutations = [lambda d: d['sources'][0].update(source='tampered'),
                     lambda d: d['sources'][0]['claims'][0].update(source_span=[True, 4]),
                     lambda d: d['sources'][0]['claims'][0].update(source_quote='wrong'),
                     lambda d: d['sources'][0]['claims'][0].update(qualifiers=['absent']),
                     lambda d: d['sources'][0].update(structural_plan=['c1'] * 4),
                     lambda d: d['sources'][1].update(id=d['sources'][0]['id']),
                     lambda d: d.update(rights_status='unknown')]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'fixture.json'
            for mutate in mutations:
                data = copy.deepcopy(self.fixture)
                mutate(data)
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    pilot.load_fixture(path)

    def test_fake_execution_is_exactly_eight_no_network(self):
        backend = FakeBackend()
        with tempfile.TemporaryDirectory() as tmp, patch('socket.socket', side_effect=AssertionError('network forbidden')):
            result = pilot.execute(tmp, self.manifest, backend)
            self.assertEqual(result['status'], 'complete')
            self.assertEqual(backend.calls, 8)
            self.assertEqual(len(result['records']), 8)
            events = [json.loads(x) for x in (Path(tmp) / 'events.jsonl').read_text().splitlines()]
            self.assertEqual(len(events), 16)
            self.assertEqual(events[0]['event'], 'generation_started')

    def test_error_consumes_attempt_stops_and_preserves_denominator(self):
        backend = FakeBackend(fail_at=2)
        with tempfile.TemporaryDirectory() as tmp:
            result = pilot.execute(tmp, self.manifest, backend)
            blind = json.loads((Path(tmp) / 'blind-review.json').read_text())
            self.assertEqual(result['status'], 'incomplete')
            self.assertEqual(backend.calls, 2)
            self.assertEqual(len(blind), 8)
            self.assertEqual(sum(x['status'] == 'not_attempted' for x in blind), 6)
            self.assertEqual(result['records'][-1]['status'], 'error_outcome_unknown')

    def test_interrupt_is_unknown_not_not_attempted(self):
        backend = FakeBackend(interrupt_at=1)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(KeyboardInterrupt):
                pilot.execute(tmp, self.manifest, backend)
            blind = json.loads((Path(tmp) / 'blind-review.json').read_text())
            self.assertEqual(sum(x['status'] == 'started_outcome_unknown' for x in blind), 1)
            self.assertEqual(backend.calls, 1)

    def test_preflight_blocker_no_generation(self):
        backend = FakeBackend()
        backend.preflight = lambda _: (_ for _ in ()).throw(RuntimeError('missing GPU'))
        with tempfile.TemporaryDirectory() as tmp:
            result = pilot.execute(tmp, self.manifest, backend)
            self.assertEqual(result['status'], 'blocked')
            self.assertEqual(backend.calls, 0)
            self.assertEqual(len(json.loads((Path(tmp) / 'blind-review.json').read_text())), 8)

    def test_blind_export_hides_arm_and_separates_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            pilot.export_blind(tmp, self.manifest, [])
            rows = json.loads((Path(tmp) / 'blind-review.json').read_text())
            keys = json.loads((Path(tmp) / 'blind-key.json').read_text())
            self.assertTrue(all('arm' not in x and 'prompt' not in x for x in rows))
            self.assertEqual({x['review_id'] for x in rows}, {x['review_id'] for x in keys})
            self.assertEqual(len({x['record_id'] for x in keys}), 8)

    def test_dry_run_imports_no_optional_model_libraries(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'run'
            self.assertEqual(pilot.main(['--output', str(out)]), 0)
            self.assertEqual(json.loads((out / 'result.json').read_text())['generation_calls'], 0)
            self.assertNotIn('torch', sys.modules)
            self.assertNotIn('transformers', sys.modules)
            with self.assertRaises(FileExistsError):
                pilot.main(['--output', str(out)])

    def test_cli_generation_refused_without_acknowledgment(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run([sys.executable, str(RUNNER), '--mode', 'generate', '--output', str(Path(tmp) / 'run')], capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn('requires explicit', proc.stderr)
            self.assertFalse((Path(tmp) / 'run').exists())

    def test_invalid_backend_response_retained_without_identity_override(self):
        backend = FakeBackend()
        backend.generate = lambda _: {'id': 'spoofed', 'arm': 'spoofed', 'output': 'RAW INVALID', 'generated_tokens': 513}
        with tempfile.TemporaryDirectory() as tmp:
            result = pilot.execute(tmp, self.manifest, backend)
            record = result['records'][0]
            self.assertEqual(record['id'], self.manifest['intended'][0]['id'])
            self.assertEqual(record['raw_response']['output'], 'RAW INVALID')
            self.assertEqual(record['status'], 'error_outcome_unknown')

    def test_malformed_fixture_objects_are_value_errors(self):
        variants = [[], {**self.fixture, 'sources': [None] * 4}]
        data = copy.deepcopy(self.fixture)
        data['sources'][0]['claims'] = [None]
        variants.append(data)
        data = copy.deepcopy(self.fixture)
        data['sources'][0]['structural_plan'] = [{}] * 4
        variants.append(data)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'fixture.json'
            for data in variants:
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    pilot.load_fixture(path)

    def test_cli_dry_run_real_subprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run([sys.executable, '-S', str(RUNNER), '--output', str(Path(tmp) / 'run')], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(proc.stdout)['status'], 'dry_run_only')


if __name__ == '__main__':
    unittest.main()
