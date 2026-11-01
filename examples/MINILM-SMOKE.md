# Actual CPU embedding smoke — 2026-11-01

This is an executed local CPU smoke, not a human/AI benchmark, not a rewrite generator, and not a successful humanization claim. All prose is invented for this experiment. No source corpus, Colab runtime, paid provider, GPU, private user text, remote model code, training, or detector was used.

## Reproducible extraction

Official model: [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41), immutable revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Its [pinned model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/README.md) declares Apache-2.0 and documents attention-mask mean pooling and L2 normalization. [Apache-2.0 terms](https://www.apache.org/licenses/LICENSE-2.0) were read; the model inventory has no separate LICENSE file. No weights or tokenizer assets are redistributed here.

`minilm-smoke-receipt.json` contains local SHA-256/size for every fetched model/tokenizer/config/card artifact, runtime versions, exact invented text, coverage, and measured outputs. Weight SHA-256: `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db` (90,868,376 bytes). The local weight digest also matches the official immutable-revision API LFS digest in `minilm-model-provenance.json`. Only safetensors weights were loaded; `local_files_only=True`, `trust_remote_code=False`, offline mode, CPU, eval/inference mode, float32, two CPU threads. Geometry and paragraph cosine use float64 normalization after float32 extraction. No package installation is done by the script. Before any ML-library import or model loading, the rerun script checks an embedded exact file/size/SHA-256 manifest, refuses symlinks and unexpected files/directories, and refuses an existing output directory. `--validate-artifacts-only` verifies the pinned files without loading a model. Post-smoke guard controls executed: valid artifacts accepted; altered config, symlink artifact, unexpected file, and existing output each rejected. The final guarded extraction was rerun successfully offline under `python -O`; explicit runtime checks remain active with assertions disabled. All four resulting embedding records are byte-identical to the earlier smoke; the included receipt is from this final guarded run.

To reproduce after installing reviewed dependencies and separately downloading the pinned artifacts listed in the receipt:

```sh
PYTHONPATH=src python examples/run_minilm_smoke.py \
  --model-dir /path/to/pinned-model-artifacts \
  --output-dir /path/to/new-results
```

Executed versions: Python 3.12.14; torch 2.9.0+cpu; transformers 4.57.1; tokenizers 0.22.2; safetensors 0.8.0; numpy 2.5.4; huggingface-hub 0.36.2. The model packages are optional extraction dependencies, not dependencies of the geometry-only library. Text segmentation is an explicit five-sentence list with intersentence spaces included in prior sentence spans. Hashes cover exact UTF-8 text and spans. Token counts include special tokens: original sentence units 14/11/13/14/13; whole paragraph 57. All variants are below 256 tokens, truncation disabled; attention-mask coverage is asserted. The shuffled record reorders **exactly the original vectors** instead of re-encoding.

## Measured results

- Original and permutation `[0,3,1,4,2]`: identical pairwise-distance mean **0.7630810964572177** and effective rank **3.911918304030324** (stable-rank difference only floating point roundoff).
- Lag-1 mean changes **0.7890609321839659 → 0.7626399126279568**. This confirms trajectory order sensitivity, not that either order is better.
- Whole-paragraph cosine to original is **0.998896679888762** after changing *twelve buses* to *twenty buses*, and **0.9986145790847565** after changing *did not establish* to *established*.

These deliberate quantity and causal-claim corruptions remain very similar in this encoder. Similarity must not act as a factual-preservation pass gate; require source-supported claim checks and source-aware review separately. Five invented sentences and one encoder cannot establish general performance or authorship. Near-one similarity is not equivalence; geometry is not an editing objective.
