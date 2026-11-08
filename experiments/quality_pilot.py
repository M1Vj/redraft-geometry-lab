#!/usr/bin/env python3
"""Offline-first, quality-only paired pilot. No downloader or detector client."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import sys
import time

MODEL = 'Qwen/Qwen3.5-9B'
REVISION = 'c202236235762e1c871ad0ccb60c8ee5ba337b9a'
MAX_NEW_TOKENS = 512
MAX_INPUT_TOKENS = 4096
GIB = 1024 ** 3
MIN_FREE_GPU = 26 * GIB
MIN_AVAILABLE_RAM = 8 * GIB
FIXTURE = Path(__file__).parent / 'fixtures' / 'quality_pilot_v1.json'
ARMS = ('ordinary', 'preservation')


def digest(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def append_event(path, event):
    with Path(path).open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(event, ensure_ascii=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def load_fixture(path=FIXTURE):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('Fixture must be an object')
    if data.get('schema_version') != 'quality-pilot-v1' or data.get('rights_status') != 'invented-for-this-pilot':
        raise ValueError('Expected explicitly invented quality-pilot-v1 fixture')
    rows = data.get('sources')
    if not isinstance(rows, list) or len(rows) != 4:
        raise ValueError('Exactly four invented sources required')
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('Source must be an object')
        if not isinstance(row.get('id'), str) or not row['id'] or row['id'] in seen:
            raise ValueError('Unique nonempty source IDs required')
        seen.add(row['id'])
        source = row.get('source')
        if not isinstance(source, str) or not source or row.get('source_sha256') != digest(source):
            raise ValueError('Source hash mismatch')
        claims = row.get('claims')
        if not isinstance(claims, list) or not claims:
            raise ValueError('Claims required')
        claim_ids = []
        for claim in claims:
            if not isinstance(claim, dict):
                raise ValueError('Claim must be an object')
            if not isinstance(claim.get('id'), str) or not claim['id'] or claim['id'] in claim_ids:
                raise ValueError('Unique claim IDs required')
            claim_ids.append(claim['id'])
            span = claim.get('source_span')
            if not isinstance(span, list) or len(span) != 2 or any(type(x) is not int for x in span):
                raise ValueError('Integer source span required')
            start, end = span
            if not 0 <= start < end <= len(source) or source[start:end] != claim.get('source_quote'):
                raise ValueError('Source-backed claim span mismatch')
            if not isinstance(claim.get('proposition'), str) or not claim['proposition']:
                raise ValueError('Claim proposition required')
            qualifiers = claim.get('qualifiers')
            if not isinstance(qualifiers, list) or any(not isinstance(q, str) or not q or q not in claim['source_quote'] for q in qualifiers):
                raise ValueError('Qualifiers must occur in source claim')
        order = row.get('structural_plan')
        if not isinstance(order, list) or len(order) != len(claim_ids) or any(not isinstance(x, str) for x in order) or set(order) != set(claim_ids):
            raise ValueError('Plan must contain each claim exactly once')
    return data


def make_prompt(row, arm):
    base = ('Rewrite the source paragraph for clear, natural English. Preserve its meaning, '
            'facts, uncertainty, attribution and important details. Do not add information. '
            'Return only the rewritten paragraph, not commentary or analysis.\n')
    if arm == 'preservation':
        base += ('Use the supplied source-backed claim ledger and proposed discourse order. '
                 'Preserve every listed claim and its qualifiers. Restructure sentences where useful '
                 'without changing relations between claims. This is a supplied plan, not permission '
                 'to invent a conclusion.\nCLAIM LEDGER:\n')
        for claim in row['claims']:
            base += f"{claim['id']}: {claim['proposition']} | qualifiers: {json.dumps(claim['qualifiers'])}\n"
        base += 'PROPOSED ORDER: ' + ', '.join(row['structural_plan']) + '\n'
    elif arm != 'ordinary':
        raise ValueError('Unknown arm')
    return base + '\nSOURCE:\n' + row['source']


def make_manifest(fixture):
    intended = []
    for i, row in enumerate(fixture['sources']):
        # Alternate first arm to reduce systematic warm-up/order confounding.
        for arm in ARMS if i % 2 == 0 else ARMS[::-1]:
            prompt = make_prompt(row, arm)
            intended.append({'id': row['id'] + '/' + arm, 'source_id': row['id'], 'arm': arm,
                             'source_sha256': row['source_sha256'], 'prompt': prompt,
                             'prompt_sha256': digest(prompt), 'status': 'not_attempted',
                             'output': None, 'generated_tokens': None, 'input_tokens': None})
    return {'schema_version': 'quality-pilot-run-v1', 'model': MODEL, 'model_revision': REVISION,
            'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'fixture': fixture, 'fixture_sha256': digest(json.dumps(fixture, sort_keys=True)),
            'settings': {'max_new_tokens': MAX_NEW_TOKENS, 'max_input_tokens': MAX_INPUT_TOKENS,
                         'do_sample': False, 'enable_thinking': False, 'num_return_sequences': 1,
                         'calls_per_arm_source': 1, 'retry': False},
            'limits': 'Equal output-token ceilings, not equal input tokens or FLOPs. Four invented sources are not a benchmark.',
            'intended': intended}


def export_blind(outdir, manifest, records):
    by_id = {r['id']: r for r in records}
    rows = []
    for item in manifest['intended']:
        record = by_id.get(item['id'], item)
        source = next(s for s in manifest['fixture']['sources'] if s['id'] == item['source_id'])
        rows.append((item['id'], {'source_id': item['source_id'], 'source': source['source'],
                    'reference_claims': source['claims'], 'output': record.get('output'),
                    'status': record.get('status', 'not_attempted'),
                    'review': {'output_support': None, 'required_source_coverage': None,
                               'critical_error': None, 'readability': None,
                               'useful_transformation': None, 'correction_burden': None}}))
    # Deterministic reproducible shuffle; key remains separate from review handoff.
    random.Random(20261102).shuffle(rows)
    blind, key = [], []
    for i, (record_id, row) in enumerate(rows):
        blind_id = f'R{i + 1:02d}'
        blind.append({'review_id': blind_id, **row})
        key.append({'review_id': blind_id, 'record_id': record_id})
    write_json(Path(outdir) / 'blind-review.json', blind)
    write_json(Path(outdir) / 'blind-key.json', key)


def execute(outdir, manifest, backend):
    """Caller owns exclusive output directory. Journal writes precede every call."""
    records = []
    journal = Path(outdir) / 'events.jsonl'
    try:
        runtime = backend.preflight(manifest)
        write_json(Path(outdir) / 'runtime.json', runtime)
    except Exception as exc:
        append_event(journal, {'event': 'preflight_blocked', 'error_type': type(exc).__name__, 'error': str(exc)})
        export_blind(outdir, manifest, records)
        return {'status': 'blocked', 'records': records, 'error': str(exc)}
    for item in manifest['intended']:
        append_event(journal, {'event': 'generation_started', 'id': item['id'], 'time_ns': time.time_ns()})
        start = time.monotonic()
        records.append({**item, 'status': 'started_outcome_unknown'})
        response = None
        try:
            response = backend.generate(item['prompt'])
            if not isinstance(response, dict):
                raise ValueError('Backend response must be an object')
            allowed = ('output', 'raw_decoded', 'generated_token_ids', 'generated_tokens',
                       'input_tokens', 'stop_reason', 'peak_gpu_allocated_bytes', 'decode_error')
            record = {**item, **{k: response[k] for k in allowed if k in response},
                      'raw_response': response, 'status': 'completed', 'elapsed_seconds': time.monotonic() - start}
            if not isinstance(record.get('output'), str) or type(record.get('generated_tokens')) is not int:
                raise ValueError('Backend result lacks output/token count')
            if not 0 <= record['generated_tokens'] <= MAX_NEW_TOKENS:
                raise ValueError('Output token budget violated')
            records[-1] = record
            append_event(journal, {'event': 'generation_completed', 'record': record})
        except Exception as exc:
            # A failed call can have consumed compute. Do not retry or conceal it.
            record = {**item, 'status': 'error_outcome_unknown', 'error_type': type(exc).__name__,
                      'error': str(exc), 'raw_response': response, 'elapsed_seconds': time.monotonic() - start}
            records[-1] = record
            append_event(journal, {'event': 'generation_error', 'record': record})
            break
        finally:
            export_blind(outdir, manifest, records)
    return {'status': 'complete' if len(records) == 8 and all(r['status'] == 'completed' for r in records) else 'incomplete',
            'records': records}


class CachedQwenBackend:
    """Explicit official conditional-generation architecture; cache-only, one GPU."""
    def __init__(self):
        self.model = None

    def preflight(self, manifest):
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        import torch
        import transformers
        from huggingface_hub import snapshot_download
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('A CUDA GPU with native BF16 support is required; no CPU fallback')
        free, total = torch.cuda.mem_get_info(0)
        available_ram = None
        if Path('/proc/meminfo').exists():
            for line in Path('/proc/meminfo').read_text().splitlines():
                if line.startswith('MemAvailable:'):
                    available_ram = int(line.split()[1]) * 1024
        if free < MIN_FREE_GPU or available_ram is None or available_ram < MIN_AVAILABLE_RAM:
            raise RuntimeError('Resource gate failed: need >=26 GiB free GPU and >=8 GiB available host RAM; not a fit guarantee')
        snapshot = Path(snapshot_download(MODEL, revision=REVISION, local_files_only=True))
        if snapshot.name != REVISION:
            raise RuntimeError('Cached snapshot does not resolve to required immutable revision')
        config = json.loads((snapshot / 'config.json').read_text())
        if config.get('architectures') != ['Qwen3_5ForConditionalGeneration'] or config.get('model_type') != 'qwen3_5':
            raise RuntimeError('Wrong cached architecture')
        index = json.loads((snapshot / 'model.safetensors.index.json').read_text())
        shards = set(index['weight_map'].values())
        if not shards or any(not (snapshot / f).is_file() for f in shards):
            raise RuntimeError('Pinned weight shards not completely cached; no download allowed')
        self.processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, local_files_only=True, trust_remote_code=False)
        self.torch = torch
        self.model_class = Qwen3_5ForConditionalGeneration
        self.input_lengths = {}
        for item in manifest['intended']:
            rendered = self.processor.apply_chat_template(self.messages(item['prompt']), tokenize=False,
                       add_generation_prompt=True, enable_thinking=False)
            if not rendered.endswith('<think>\n\n</think>\n\n'):
                raise RuntimeError('Pinned thinking-disabled chat-template suffix not honored')
            inputs = self.tokenize(item['prompt'])
            count = int(inputs['input_ids'].shape[-1])
            if count <= 0 or count > MAX_INPUT_TOKENS:
                raise RuntimeError('Input token limit violated; truncation is prohibited')
            self.input_lengths[item['id']] = count
        return {'torch': torch.__version__, 'transformers': transformers.__version__, 'python': platform.python_version(),
                'gpu': torch.cuda.get_device_name(0), 'free_gpu_bytes': free, 'total_gpu_bytes': total,
                'available_ram_bytes': available_ram, 'model_revision': REVISION, 'cached_shards': sorted(shards),
                'architecture': config['architectures'][0], 'input_tokens': self.input_lengths,
                'tokenization_preflight': 'passed', 'generation_tested': False,
                'small_artifact_sha256': {name: hashlib.sha256((snapshot / name).read_bytes()).hexdigest()
                    for name in ('config.json', 'chat_template.jinja', 'tokenizer_config.json', 'tokenizer.json')
                    if (snapshot / name).is_file()},
                'shard_sizes_bytes': {name: (snapshot / name).stat().st_size for name in sorted(shards)},
                'warning': 'Resource heuristic passed, not measured model fit or output quality.'}

    @staticmethod
    def messages(prompt):
        return [{'role': 'user', 'content': [{'type': 'text', 'text': prompt}]}]

    def tokenize(self, prompt):
        return self.processor.apply_chat_template(self.messages(prompt), tokenize=True,
                   add_generation_prompt=True, enable_thinking=False, return_dict=True, return_tensors='pt')

    def generate(self, prompt):
        if self.model is None:
            self.model = self.model_class.from_pretrained(MODEL, revision=REVISION, local_files_only=True,
                         trust_remote_code=False, dtype=self.torch.bfloat16, device_map={'': 0}, low_cpu_mem_usage=True)
            self.model.eval()
        inputs = self.tokenize(prompt).to('cuda:0')
        input_length = int(inputs['input_ids'].shape[-1])
        self.torch.cuda.reset_peak_memory_stats(0)
        with self.torch.inference_mode():
            output_ids = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                          num_return_sequences=1, use_cache=True)
        new_ids = output_ids[0, input_length:]
        ids = new_ids.tolist()
        eos = self.model.generation_config.eos_token_id
        eos_ids = eos if isinstance(eos, list) else [eos]
        decoded = {'output': None, 'raw_decoded': None}
        try:
            decoded['output'] = self.processor.decode(new_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            decoded['raw_decoded'] = self.processor.decode(new_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        except Exception as exc:
            decoded['decode_error'] = type(exc).__name__ + ': ' + str(exc)
        return {**decoded,
                'generated_token_ids': ids, 'generated_tokens': len(ids), 'input_tokens': input_length,
                'stop_reason': 'eos' if ids and ids[-1] in eos_ids else 'length_or_other',
                'peak_gpu_allocated_bytes': self.torch.cuda.max_memory_allocated(0)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('dry-run', 'preflight', 'generate'), default='dry-run')
    parser.add_argument('--fixture', type=Path, default=FIXTURE)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--acknowledge-authorized-local-compute', action='store_true')
    args = parser.parse_args(argv)
    if args.mode == 'generate' and not args.acknowledge_authorized_local_compute:
        parser.error('Generation requires explicit authorized-local-compute acknowledgment')
    fixture = load_fixture(args.fixture)
    manifest = make_manifest(fixture)
    args.output.mkdir(parents=True, exist_ok=False)  # Never resume/retry/overwrite an existing run.
    write_json(args.output / 'manifest.json', manifest)
    if args.mode == 'dry-run':
        export_blind(args.output, manifest, [])
        result = {'status': 'dry_run_only', 'generation_calls': 0, 'tokenization_preflight': 'not_run'}
    elif args.mode == 'preflight':
        try:
            write_json(args.output / 'runtime.json', CachedQwenBackend().preflight(manifest))
            result = {'status': 'preflight_only', 'generation_calls': 0}
        except Exception as exc:
            result = {'status': 'blocked', 'error_type': type(exc).__name__, 'error': str(exc)}
        export_blind(args.output, manifest, [])
    else:
        result = execute(args.output, manifest, CachedQwenBackend())
    write_json(args.output / 'result.json', result)
    print(json.dumps({'status': result['status'], 'output': str(args.output)}))
    return 2 if result['status'] in ('blocked', 'incomplete') else 0


if __name__ == '__main__':
    sys.exit(main())
