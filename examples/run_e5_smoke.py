import os
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_VISIBLE_DEVICES='',HF_HUB_DISABLE_TELEMETRY='1')
import json,hashlib,pathlib,platform,importlib.metadata,time
import argparse
from _artifact_hashes import sha256_file
parser=argparse.ArgumentParser(description='Offline CPU extraction using previously downloaded pinned model artifacts; no downloads.')
parser.add_argument('--model-dir',required=True,type=pathlib.Path)
parser.add_argument('--output-dir',type=pathlib.Path)
parser.add_argument('--validate-artifacts-only',action='store_true')
args=parser.parse_args(); model_dir=args.model_dir.absolute(); out=args.output_dir
EXPECTED_FILES = {'README.md': {'bytes': 67561, 'sha256': '127d92b493963c5e7f74fcad5190546e19e404e5ff5b5c0c606dbcda57ca530e'}, 'config.json': {'bytes': 650, 'sha256': '01cc39aa39538a8179aa131c8a16adc03b506c92009f091502e4eb0c702f5f78'}, 'model.safetensors': {'bytes': 437955512, 'sha256': 'd0d559c47d5f71b1d280b13b62a2657f3e3bc70c0786f9ab91a36545e6a8f693'}, 'special_tokens_map.json': {'bytes': 125, 'sha256': 'b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3'}, 'tokenizer.json': {'bytes': 711396, 'sha256': 'd241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66'}, 'tokenizer_config.json': {'bytes': 314, 'sha256': 'ae83fa6ca0333117ff12606020af925d648667ef70d92ff7f27d781ba0ca4544'}, 'vocab.txt': {'bytes': 231508, 'sha256': '07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3'}}
# Reject links, unexpected inventory, and altered bytes before importing ML libraries.
if any(p.is_symlink() for p in (model_dir, *model_dir.parents)):
    parser.error('model directory or ancestor is a symlink')
if not model_dir.is_dir(): parser.error('model directory does not exist')
paths=list(model_dir.rglob('*'))
if any(p.is_symlink() for p in paths): parser.error('model artifacts must not contain symlinks')
actual={p.relative_to(model_dir).as_posix() for p in paths if p.is_file()}
if actual != set(EXPECTED_FILES): parser.error('model file inventory differs from pinned manifest')
if any(p.is_dir() and True for p in paths):
    parser.error('unexpected model directory')
for name, expected in EXPECTED_FILES.items():
    path=model_dir/name
    if path.stat().st_size != expected['bytes'] or sha256_file(path) != expected['sha256']:
        parser.error('pinned artifact mismatch: '+name)
if args.validate_artifacts_only:
    print('All pinned artifact sizes and SHA-256 hashes verified; no model loaded.')
    raise SystemExit(0)
if out is None: parser.error('--output-dir is required for inference')
if out.exists() or out.is_symlink(): parser.error('output directory must be new; refusing overwrite')
if any(p.is_symlink() for p in out.absolute().parents): parser.error('output ancestor is a symlink')
import resource
available_kib = int(next(line.split()[1] for line in pathlib.Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))
if available_kib < 1800 * 1024:
    parser.error('less than 1800 MiB available RAM; refusing model load')
import torch, numpy as np
from transformers import AutoTokenizer, AutoModel
from redraft_geometry_lab.geometry import analyze, compare_spaces
rev = 'f52bf8ec8c7124536f0efb74aca902b2995e5bcd'
# Source and alignment identities are verified against the checked-in MiniLM fixture.
base = pathlib.Path(__file__).resolve().parent
left_path = base / 'minilm-smoke-original.json'
left_bytes = left_path.read_bytes()
if hashlib.sha256(left_bytes).hexdigest() != '81aebbf2b83004f8d8f2c3ab7ce042a871c93d60a0896bf7ebf27cb5f5f5479e':
    parser.error('pinned MiniLM record mismatch')
left = json.loads(left_bytes)
sentences = ['A fictional town tested a new bus timetable for two weeks. ', 'The trial involved twelve buses on three routes. ', 'Average waiting time fell from ten minutes to eight minutes. ', 'The observers did not establish that the timetable caused the change. ', 'Rain and school holidays may also have affected passenger demand.']
if hashlib.sha256(''.join(sentences).encode()).hexdigest() != left['text_sha256']:
    raise ValueError('source mismatch')
torch.set_num_threads(2); torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
model = AutoModel.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False, use_safetensors=True).to('cpu').eval()
inputs = ['query: ' + s for s in sentences]
counts = [len(ids) for ids in tok(inputs, padding=False, truncation=False)['input_ids']]
if max(counts) > 512: raise ValueError('input exceeds pinned token budget')
batch = tok(inputs, padding=True, truncation=False, return_tensors='pt')
if int(batch['attention_mask'].sum()) != sum(counts): raise ValueError('incomplete coverage')
started = time.time()
with torch.inference_mode():
    hidden = model(**batch).last_hidden_state
    mask = batch['attention_mask'].unsqueeze(-1).to(hidden.dtype)
    vectors = torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), p=2, dim=1).numpy()
if vectors.shape != (5,768) or not np.isfinite(vectors).all(): raise ValueError('invalid vectors')
right = dict(left)
right['vectors'] = vectors.tolist()
right['provenance'] = dict(encoder='intfloat/e5-base-v2', revision=rev, tokenizer_revision=rev, layer='last_hidden_state', pooling='query-prefix;attention-mask-mean-then-L2', precision='float32 CPU; downstream geometry float64', segmentation_revision=left['provenance']['segmentation_revision'])
right['coverage'] = dict(expected_tokens=sum(counts), covered_tokens=sum(counts), truncated=False)
comparison = compare_spaces(left, right)
receipt = dict(hub_metadata_sha256='179c985139b65a9b100c9ae432ba7da59ad2c872c9395c5312506163aafda19f', official_weight_lfs_sha256='d0d559c47d5f71b1d280b13b62a2657f3e3bc70c0786f9ab91a36545e6a8f693', model='intfloat/e5-base-v2', revision=rev, license='MIT model-card declaration; no separate LICENSE in selected inventory', device='cpu', python=platform.python_version(), versions={n:importlib.metadata.version(n) for n in ['torch','transformers','tokenizers','safetensors','numpy','huggingface-hub']}, model_files=EXPECTED_FILES, minilm_record_sha256=hashlib.sha256(left_bytes).hexdigest(), source_sentences=sentences, input_prefix='query: ', per_sentence_tokens_including_prefix_and_special_tokens=counts, input_token_limit=512, available_ram_kib_before_import=available_kib, peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, inference_analysis_seconds=time.time()-started, diagnostics=analyze(right), comparison=comparison, limitations=['Five invented aligned sentences; no human/AI dataset or validity evidence.', 'Different training, tokenization, prefix, pooling context and dimensions confound any apparent agreement.', 'Ten pair distances share only five units; no independent-sample significance claim.', 'No reconstruction, trained humanizer, generation, detector, Colab or paid calls.'])
out.mkdir(parents=True, exist_ok=False)
(out/'e5-smoke-original.json').write_text(json.dumps(right,indent=2,allow_nan=False)+'\n')
(out/'e5-smoke-receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
print(json.dumps(comparison,indent=2))
