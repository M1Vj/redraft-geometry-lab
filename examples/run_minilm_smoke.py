import os
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_VISIBLE_DEVICES='',HF_HUB_DISABLE_TELEMETRY='1')
import json,hashlib,pathlib,platform,importlib.metadata,time
import argparse
parser=argparse.ArgumentParser(description='Offline CPU extraction using previously downloaded pinned model artifacts; no downloads.')
parser.add_argument('--model-dir',required=True,type=pathlib.Path)
parser.add_argument('--output-dir',type=pathlib.Path)
parser.add_argument('--validate-artifacts-only',action='store_true')
args=parser.parse_args(); model_dir=args.model_dir.absolute(); out=args.output_dir
EXPECTED_FILES = {'1_Pooling/config.json': {'bytes': 190, 'sha256': '4be450dde3b0273bb9787637cfbd28fe04a7ba6ab9d36ac48e92b11e350ffc23'}, 'README.md': {'bytes': 10502, 'sha256': 'dcd602d2fd35c203a247304a06fec6654a12f7941b739f9221a064fe8dc3b7f0'}, 'config.json': {'bytes': 612, 'sha256': '953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41'}, 'model.safetensors': {'bytes': 90868376, 'sha256': '53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db'}, 'sentence_bert_config.json': {'bytes': 53, 'sha256': 'fc1993fde0a95c24ec6c022539d41cf6e2f7c9721e5415d6fb6897472a9cd4b7'}, 'special_tokens_map.json': {'bytes': 112, 'sha256': '303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3'}, 'tokenizer.json': {'bytes': 466247, 'sha256': 'be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037'}, 'tokenizer_config.json': {'bytes': 350, 'sha256': 'acb92769e8195aabd29b7b2137a9e6d6e25c476a4f15aa4355c233426c61576b'}, 'vocab.txt': {'bytes': 231508, 'sha256': '07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3'}}
# Reject links, unexpected inventory, and altered bytes before importing ML libraries.
if any(p.is_symlink() for p in (model_dir, *model_dir.parents)):
    parser.error('model directory or ancestor is a symlink')
if not model_dir.is_dir(): parser.error('model directory does not exist')
paths=list(model_dir.rglob('*'))
if any(p.is_symlink() for p in paths): parser.error('model artifacts must not contain symlinks')
actual={p.relative_to(model_dir).as_posix() for p in paths if p.is_file()}
if actual != set(EXPECTED_FILES): parser.error('model file inventory differs from pinned manifest')
if any(p.is_dir() and p.relative_to(model_dir).as_posix() != '1_Pooling' for p in paths):
    parser.error('unexpected model directory')
for name, expected in EXPECTED_FILES.items():
    path=model_dir/name
    if path.stat().st_size != expected['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest() != expected['sha256']:
        parser.error('pinned artifact mismatch: '+name)
if args.validate_artifacts_only:
    print('All pinned artifact sizes and SHA-256 hashes verified; no model loaded.')
    raise SystemExit(0)
if out is None: parser.error('--output-dir is required for inference')
if out.exists() or out.is_symlink(): parser.error('output directory must be new; refusing overwrite')
if any(p.is_symlink() for p in out.absolute().parents): parser.error('output ancestor is a symlink')
import torch,numpy as np
from transformers import AutoTokenizer,AutoModel
from redraft_geometry_lab.geometry import analyze
out.mkdir(parents=True,exist_ok=False)

rev='1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
sentences=['A fictional town tested a new bus timetable for two weeks. ', 'The trial involved twelve buses on three routes. ', 'Average waiting time fell from ten minutes to eight minutes. ', 'The observers did not establish that the timetable caused the change. ', 'Rain and school holidays may also have affected passenger demand.']
variants={'original':sentences,'number_changed':[s.replace('twelve buses','twenty buses') for s in sentences],'negation_removed':[s.replace('did not establish','established') for s in sentences]}
torch.set_num_threads(2);torch.manual_seed(0)
tok=AutoTokenizer.from_pretrained(model_dir,local_files_only=True,trust_remote_code=False)
model=AutoModel.from_pretrained(model_dir,local_files_only=True,trust_remote_code=False,use_safetensors=True).to('cpu').eval()
def encode(ss):
 full=tok(ss,padding=False,truncation=False); counts=[len(x) for x in full['input_ids']]
 if max(counts)>256: raise ValueError('input exceeds pinned 256-token budget')
 batch=tok(ss,padding=True,truncation=False,return_tensors='pt')
 if batch['attention_mask'].sum().item()!=sum(counts): raise ValueError('token coverage mismatch')
 with torch.inference_mode():
  hidden=model(**batch).last_hidden_state;mask=batch['attention_mask'].unsqueeze(-1).to(hidden.dtype);v=(hidden*mask).sum(1)/mask.sum(1);v=torch.nn.functional.normalize(v,p=2,dim=1)
 return v.numpy(),counts
def record(name,ss,v,counts):
 text=''.join(ss);rows=[];start=0
 for i,s in enumerate(ss):rows.append(dict(id=f's{i}',sha256=hashlib.sha256(s.encode()).hexdigest(),start=start,end=start+len(s)));start+=len(s)
 return dict(schema_version='1.0',document_id='invented-bus-'+name,source_family='invented-bus-smoke-v1',text_sha256=hashlib.sha256(text.encode()).hexdigest(),text_length=len(text),sentences=rows,vectors=v.tolist(),provenance=dict(encoder='sentence-transformers/all-MiniLM-L6-v2',revision=rev,tokenizer_revision=rev,layer='last_hidden_state',pooling='attention-mask-mean-then-L2',precision='float32 CPU; downstream geometry float64',segmentation_revision='explicit-sentence-list-v1'),coverage=dict(expected_tokens=sum(counts),covered_tokens=sum(counts),truncated=False))
start=time.time();results={};vectors={};records={};counts_all={}
for name,ss in variants.items():
 v,c=encode(ss);vectors[name]=v;counts_all[name]=c;records[name]=record(name,ss,v,c);results[name]=analyze(records[name])
order=[0,3,1,4,2];ss=[sentences[i] for i in order];v=vectors['original'][order].copy();c=[counts_all['original'][i] for i in order];records['shuffled']=record('shuffled',ss,v,c);results['shuffled']=analyze(records['shuffled'])
if not np.array_equal(v, vectors['original'][order]): raise ValueError('shuffle is not exact vector permutation')
paragraphs={name:''.join(ss) for name,ss in variants.items()};pv,pc=encode(list(paragraphs.values()));names=list(paragraphs)
pv64=pv.astype(np.float64); pv64/=np.linalg.norm(pv64,axis=1,keepdims=True)
fidelity={name:float(np.clip(pv64[0]@pv64[i],-1,1)) for i,name in enumerate(names)}
manifest={str(p.relative_to(model_dir)):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted((model_dir).rglob('*')) if p.is_file()}
receipt=dict(model='sentence-transformers/all-MiniLM-L6-v2',revision=rev,license='Apache-2.0 (model-card declaration; no separate LICENSE file in model inventory)',device='cpu',dtype='float32',python=platform.python_version(),versions={n:importlib.metadata.version(n) for n in ['torch','transformers','tokenizers','safetensors','numpy','huggingface-hub']},elapsed_inference_analysis_seconds=time.time()-start,model_files=manifest,sentences=variants,per_sentence_token_counts_including_special_tokens=counts_all,paragraph_token_counts_including_special_tokens=dict(zip(names,pc)),paragraph_cosine_to_original=fidelity,shuffle_order_zero_based=order,shuffle_reuses_exact_original_vectors=True,diagnostics=results,limitations=['Invented synthetic smoke only, not a human/AI benchmark.','Semantic similarity is not factual preservation: changed quantities and removed causal uncertainty are deliberate corruptions.','No generation, detector, Colab, GPU, provider calls, training or private corpus.','Mean pooled sentence embeddings ignore document context; geometry is descriptive, not a quality objective.'])
for name,r in records.items():(out/f'minilm-smoke-{name}.json').write_text(json.dumps(r,indent=2)+'\n')
(out/'minilm-smoke-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(dict(paragraph_cosine_to_original=fidelity,cloud_original=results['original']['cloud'],cloud_shuffled=results['shuffled']['cloud'],lag1_original=results['original']['trajectory']['lag_cosine_distance']['1'],lag1_shuffled=results['shuffled']['trajectory']['lag_cosine_distance']['1'],versions=receipt['versions']),indent=2))
