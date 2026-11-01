# Real two-encoder alignment smoke — 2026-11-01

This bounded CPU experiment closes the earlier **real first encoder + synthetic second space** integration gap. It is not a human/AI study, a reconstruction experiment, or evidence of improved rewriting. The only text is the five invented bus-timetable sentences in the existing [MiniLM smoke](MINILM-SMOKE.md).

## Executed result

| Measurement | MiniLM | E5-base-v2 |
|---|---:|---:|
| Dimensions | 384 | 768 |
| Sentence units | 5 | 5 |
| Mean within-space cosine distance | 0.7630810964572177 | 0.23914360487400055 |
| Centered entropy effective rank (not intrinsic dimension) | 3.911918304030324 | 3.9161994475407274 |

Across the same ten aligned sentence pairs, distance Pearson correlation was **0.45028912119975967**, and mean absolute distance difference was **0.5239374915832171**. The existing CLI accepted the different dimensions and strict matching source identities. It never subtracts coordinates across encoders. These ten distances share only five units: they are not ten independent examples, and no significance or generalization is claimed.

The scale difference is important: treating raw geometry thresholds as encoder-independent is unjustified here. Similar effective ranks also do not establish equivalent semantics or quality. Training data/objective, tokenizer, architecture, dimensions, prefix and contextualization all differ; this smoke cannot isolate their individual effects. Each sentence is encoded separately, so neither encoder sees document-level discourse context.

## Artifact and extraction provenance

Official ungated/public [intfloat/e5-base-v2](https://huggingface.co/intfloat/e5-base-v2/tree/f52bf8ec8c7124536f0efb74aca902b2995e5bcd), immutable revision `f52bf8ec8c7124536f0efb74aca902b2995e5bcd`. The [pinned model card](https://huggingface.co/intfloat/e5-base-v2/blob/f52bf8ec8c7124536f0efb74aca902b2995e5bcd/README.md) declares MIT and specifies query prefix for nonretrieval use, attention-mask mean pooling and L2 normalization. No separate LICENSE was present in selected inventory; no model assets are redistributed.

Safetensors: 437,955,512 bytes; SHA256 `d0d559c47d5f71b1d280b13b62a2657f3e3bc70c0786f9ab91a36545e6a8f693`, matched against official immutable-revision API LFS metadata before use. [Receipt](e5-smoke-receipt.json) records selected artifact hashes, metadata digest, exact source, counts, versions and process peak RSS. The pinned MiniLM record is hash-checked. Input `query: ` prefixes are deliberate model preprocessing, not source text: sentence hashes/spans remain aligned to the original unprefixed prose; coverage counts explicitly include prefixes and special tokens.

Counts: **16/13/15/16/15**, below E5's 512-token budget; truncation disabled and attention-mask sum checked. CPU float32 eval/inference mode, two threads; geometry normalizes float64. No other model was allocated concurrently. Available RAM was checked before import with a 1800 MiB minimum; observed peak process RSS was about 652 MiB. This Linux gate is a conservative local preflight, not a guarantee against concurrent system memory changes.

The first attempt used a Python lacking torch and failed before loading a model or writing outputs. The successful run reused the already-installed isolated Python 3.12.14 environment with torch 2.9.0+cpu and the pinned Transformers 4.57.1 target. No duplicate torch installation, account login, Colab, GPU, provider call or spending occurred.

## Reproduction and tests

`run_e5_smoke.py` performs no downloads or installations. Supply a directory containing **exactly** its embedded pinned artifact inventory. It rejects changed/missing/extra files, symlinks and existing output directories before ML imports, and uses local-only loading, safetensors and `trust_remote_code=False`. Explicit checks work under `python -O`.

```sh
PYTHONPATH=src python -O examples/run_e5_smoke.py \
  --model-dir /your/pinned-e5-artifacts --validate-artifacts-only
PYTHONPATH=src python -O examples/run_e5_smoke.py \
  --model-dir /your/pinned-e5-artifacts --output-dir /your/new-output
PYTHONPATH=src python -m redraft_geometry_lab.cli compare \
  examples/minilm-smoke-original.json examples/e5-smoke-original.json
PYTHONPATH=src python -m unittest discover -s tests -v
```

Optional extraction dependencies are those recorded in the receipt, not core library requirements. This contribution adds six tests: actual shapes/receipt, full prefixed coverage, rejected misalignment, coordinate-permutation invariance, real CLI comparison, and missing-artifact refusal under optimized Python. Together with the existing suite, **37 tests passed**. Metric comparisons allow 1e-12 floating-point tolerance across installed NumPy versions. No hosted CI or human/AI discrimination validation is implied.

A meaningful next scientific step would preregister held-out source-family/genre/generator evaluation with matched segmentation, multiple encoder views and independent semantic-preservation judgments. This five-sentence integration check alone does not justify choosing an encoder, training a humanizer, or optimizing text toward any manifold.
