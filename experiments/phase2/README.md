# Phase 2 Reproduction Runbook (`W0`–`W7`)

This directory contains the pinned, resumable GPU execution scripts for **Redraft Geometry Lab Phase 2 (v2.1)**. For full scientific hypotheses, controls, kill criteria, and data-rights rules, see [`docs/phase2-preregistration.md`](../../docs/phase2-preregistration.md).

## 1. Installation & Optional Extras

The core `redraft-geometry-lab` package (`src/` and `tests/`) depends **only on Python 3.11+ and NumPy 2.x** so minimum-runtime CI stays pure-NumPy and offline. Phase 2 GPU execution and plotting dependencies are isolated behind optional extras in [`pyproject.toml`](../../pyproject.toml):

```bash
# Core pure-NumPy package only (matches CI)
pip install -e .

# GPU execution environment for W0–W7 (pinned Phase 2 v2.1 runtime contract)
pip install -e ".[ml]"

# Optional figure & statistical plotting utilities
pip install -e ".[paper]"
```

Key pinned `[ml]` runtime versions (verified in `experiments/phase2/config.py`):
- `torch>=2.6` (required for safe `.bin` loading on `lytang/MiniCheck-Flan-T5-Large` and `BAAI/bge-m3`)
- `vllm==0.34.0`
- `transformers>=5.16.1,<5.23.0`
- `hf_transfer>=0.1.9`, `datasets>=3.0`, `huggingface_hub>=0.27`, `accelerate>=1.0`, `sentencepiece>=0.2`

Recommended environment exports for every GPU burst:

```bash
export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false
```

`llm_runner.py` automatically enforces `enable_thinking=False` + `temperature=0.0` on all Qwen3/3.5 models, `ignore_patterns=["consolidated.safetensors"]` on both Mistral models, explicit deterministic `system_prompt` messages on `olmo3_7b` and `mistral_small_24b`, and vLLM bounds `--max-model-len 4096 --max-num-seqs 16`.

## 2. Offline Preflight Check (Zero GPU / Zero ML Deps)

Before allocating any GPU, verify all 16 model SHAs, 8 dataset SHAs, cross-family judge assignments, opposite NLI `id2label` expectations, and Phase 2 runtime guards locally:

```bash
python3 -m unittest experiments/tests/test_phase2_scripts_config.py -v
```

*(Keep Phase 2 script tests under `experiments/tests/`, never under `tests/`, so CI discovers only pure-NumPy library tests.)*

## 3. Hardware Tiers & Burst Matrix

Every burst is sized to finish within `<= 35 minutes` and writes resumable JSONL outputs plus a SHA-256 summary receipt. **Never load two 24B–32B models inside the same burst.**

| Burst | Track | Recommended Hardware | Script | Key Environment Variables |
|---|---|---|---|---|
| **W0.1** | Preflight Smoke | `T4 HIGH_RAM` (16 GB VRAM) | `w0_preflight_smoke.py` | *(none)* |
| **W1.1** | Corpus Build | `T4 HIGH_RAM` | `w1_build_corpora.py` *(or combined `w0_w1_combined.py`)* | `W1_OUT_DIR` (optional) |
| **W2.1–W2.3** | H1 Verifier & Cosine Audit | `T4 HIGH_RAM` | `w2_h1_verifier_audit.py` | *(none)* |
| **W2.4** | H1 Modality Witness | `A100` / `G4` | `w2_4_witness.py` | `W2_WITNESS_MODEL=qwen3_14b\|mistral_7b`, `W2_USE_VLLM=1\|0` |
| **W3.1** | H2 Ledger Extraction (50/50) | `H100` (80 GB, 1 model/burst) | `w3_h2_extract_ledgers.py` | `W3_MODE=extract`, `W3_MODEL=qwen3_32b\|mistral_small_24b`, `W3_SPLIT=dev\|test` |
| **W3.2** | H2 Cross-Family Audit | `H100` (80 GB, 1 model/burst) | `w3_h2_extract_ledgers.py` | `W3_MODE=audit`, `W3_MODEL=mistral_small_24b\|qwen3_32b`, `W3_SPLIT=dev\|test` |
| **W4.1–W4.5** | H2 6-Arm Factorial Gen | `A100` / `G4` | `w4_h2_generate_factorial.py` | `W4_GENERATOR=qwen35_9b\|olmo3_7b\|mistral_7b`, `W4_SHARD`, `W4_NUM_SHARDS`, `W4_USE_VLLM` |
| **W4.6** | H2 Verifier & Order Grading | `T4 HIGH_RAM` | `w4_6_grade_h2_verifier.py` | *(none)* |
| **W5.1–W5.6** | H2 Blind Cross-Family Judges | `H100` (80 GB, 1 model/burst) | `w5_h2_blind_adjudicate.py` | `W5_TRACK=h2`, `W5_JUDGE=mistral_small_24b\|olmo2_32b\|qwen3_32b`, `W5_SHARD`, `W5_NUM_SHARDS` |
| **W6.1–W6.8** | H3 Multi-View Trajectories | `T4 HIGH_RAM` | `w6_h3_extract_trajectories.py` | `W6_PANEL=raid\|h2`, `W6_ENCODERS=e5_large,bge_m3,modernbert_embed,qwen3_embed_06b,minilm` |
| **W7.1–W7.2** | H4 $K=3$ Candidate Gen | `A100` / `G4` | `w7_h4_selection_ablation.py` | `W7_MODE=generate`, `W7_GENERATOR=qwen35_9b\|olmo3_7b`, `W7_USE_VLLM` |
| **W7.3** | H4 Scoring & `S0–S3` Select | `T4 HIGH_RAM` | `w7_h4_selection_ablation.py` | `W7_MODE=select`, `W7_H3A_PASSED=1\|0` |
| **W7.4** | H4 Blind Judge B | `H100` (80 GB, 1 model/burst) | `w5_h2_blind_adjudicate.py` | `W5_TRACK=h4`, `W5_JUDGE=mistral_small_24b` |
| **W7.5a** | H4 Blind Judge C | `H100` (80 GB, 1 model/burst) | `w5_h2_blind_adjudicate.py` | `W5_TRACK=h4`, `W5_JUDGE=olmo2_32b` |
| **W7.5b** | H4 Blind Judge A | `H100` (80 GB, 1 model/burst) | `w5_h2_blind_adjudicate.py` | `W5_TRACK=h4`, `W5_JUDGE=qwen3_32b` |

## 4. Exact Execution Sequence (`W0` -> `W7`)

### Stage W0–W1: Preflight Smoke & Deterministic Corpus Build (`T4 HIGH_RAM`)

```bash
# Run combined preflight + corpus builder (or run w0_preflight_smoke.py then w1_build_corpora.py)
python3 experiments/phase2/w0_w1_combined.py
```

**Gate 1:** Confirm `W0.1` exits `0` with verified `DeBERTa` (`0=entailment, 2=contradiction`) vs. `RoBERTa` (`2=entailment, 0=contradiction`), passing `MiniCheck-Flan-T5-Large` seq2seq sanity probabilities, closed `<think>\n\n</think>\n\n` suffix on all 3 Qwen3/3.5 models, and clean parquet streams before spending `A100`/`H100` compute.

### Stage W2: H1 Verifier & Cosine Blindspot Audit (`T4 HIGH_RAM` -> `A100/G4`)

```bash
# W2.1–W2.3 on T4 HIGH_RAM: 6 cosine encoders + deterministic audit + bidirectional MiniCheck/DeBERTa/RoBERTa
python3 experiments/phase2/w2_h1_verifier_audit.py

# W2.4 on A100/G4: 1-question FACTWASH witness (run both Qwen3-14B and non-Qwen Mistral-7B)
W2_WITNESS_MODEL=qwen3_14b  W2_USE_VLLM=1 python3 experiments/phase2/w2_4_witness.py
W2_WITNESS_MODEL=mistral_7b W2_USE_VLLM=1 python3 experiments/phase2/w2_4_witness.py
```

**Gate 2:** Freeze witness-free `Redraft-Verify-v2` thresholds strictly on `>= 250` non-copy Dev positives (excluding the 100 exact-copy sanity pairs). Any corruption class with Test `FNR@5%FPR > 0.25` is marked `diagnostic-only`.

### Stage W3: H2 Balanced 50/50 Ledger Extraction & Opposite-Family Audit (`H100`, Dev-First)

Run `W3_SPLIT=dev` first (40 Dev families) and verify `< 5%` 8-gram leakage and `<= 10%` gold omission before running `W3_SPLIT=test` (80 Held-Out Test families):

```bash
# W3.1 Dev-first 50/50 extraction (single model per H100 burst)
W3_MODE=extract W3_SPLIT=dev W3_MODEL=qwen3_32b         python3 experiments/phase2/w3_h2_extract_ledgers.py
W3_MODE=extract W3_SPLIT=dev W3_MODEL=mistral_small_24b python3 experiments/phase2/w3_h2_extract_ledgers.py

# W3.2 Opposite-family Dev audit (Gate 3 check)
W3_MODE=audit   W3_SPLIT=dev W3_MODEL=mistral_small_24b python3 experiments/phase2/w3_h2_extract_ledgers.py
W3_MODE=audit   W3_SPLIT=dev W3_MODEL=qwen3_32b         python3 experiments/phase2/w3_h2_extract_ledgers.py

# After Gate 3 passes on Dev, repeat with W3_SPLIT=test
W3_MODE=extract W3_SPLIT=test W3_MODEL=qwen3_32b         python3 experiments/phase2/w3_h2_extract_ledgers.py
W3_MODE=extract W3_SPLIT=test W3_MODEL=mistral_small_24b python3 experiments/phase2/w3_h2_extract_ledgers.py
W3_MODE=audit   W3_SPLIT=test W3_MODEL=mistral_small_24b python3 experiments/phase2/w3_h2_extract_ledgers.py
W3_MODE=audit   W3_SPLIT=test W3_MODEL=qwen3_32b         python3 experiments/phase2/w3_h2_extract_ledgers.py
```

### Stage W4: H2 6-Arm Factorial Generation (`A100/G4`) & Verifier Grading (`T4 HIGH_RAM`)

```bash
# W4.1–W4.3: Qwen3.5-9B (batched HF across 3 shards)
for shard in 0 1 2; do
  W4_GENERATOR=qwen35_9b W4_SHARD=$shard W4_NUM_SHARDS=3 W4_USE_VLLM=0 \
    python3 experiments/phase2/w4_h2_generate_factorial.py
done

# W4.4–W4.5: Olmo-3-7B and Mistral-7B-v0.3 (vLLM BF16)
W4_GENERATOR=olmo3_7b   W4_SHARD=0 W4_NUM_SHARDS=1 W4_USE_VLLM=1 python3 experiments/phase2/w4_h2_generate_factorial.py
W4_GENERATOR=mistral_7b W4_SHARD=0 W4_NUM_SHARDS=1 W4_USE_VLLM=1 python3 experiments/phase2/w4_h2_generate_factorial.py

# W4.6 on T4 HIGH_RAM: Witness-free Redraft-Verify-v2 + Kendall's tau order grading
python3 experiments/phase2/w4_6_grade_h2_verifier.py
```

### Stage W5: H2 Cross-Family Blinded Rubric Adjudication (`H100`, Single Model / Burst)

```bash
for judge in mistral_small_24b olmo2_32b qwen3_32b; do
  for shard in 0 1; do
    W5_TRACK=h2 W5_JUDGE=$judge W5_SHARD=$shard W5_NUM_SHARDS=2 \
      python3 experiments/phase2/w5_h2_blind_adjudicate.py
  done
done
```

### Stage W6: H3 Multi-View Trajectory Extraction (`T4 HIGH_RAM`)

```bash
# Extract RAID (800 source_id families x 3 + 600 permuted) and H2 revision panels
for panel in raid h2; do
  W6_PANEL=$panel W6_ENCODERS=e5_large,minilm          python3 experiments/phase2/w6_h3_extract_trajectories.py
  W6_PANEL=$panel W6_ENCODERS=bge_m3                   python3 experiments/phase2/w6_h3_extract_trajectories.py
  W6_PANEL=$panel W6_ENCODERS=modernbert_embed         python3 experiments/phase2/w6_h3_extract_trajectories.py
  W6_PANEL=$panel W6_ENCODERS=qwen3_embed_06b          python3 experiments/phase2/w6_h3_extract_trajectories.py
done
```

**Gate 4:** Set `W7_H3A_PASSED=1` in Stage W7 only if sentence-segmented `B2` beats `B0 + B1` by `>= +0.03` AUROC on Dev coherence across `>= 3/4` encoder families; otherwise set `W7_H3A_PASSED=0` to gate-prune `S3`.

### Stage W7: H4 Selection Ablation (`A100/G4` -> `T4 HIGH_RAM` -> `H100` Single-Model Bursts)

```bash
# W7.1–W7.2 on A100/G4: K=3 stochastic candidates (seeds 101–103) on seed-20261204 40-family slice
W7_MODE=generate W7_GENERATOR=qwen35_9b W7_USE_VLLM=0 python3 experiments/phase2/w7_h4_selection_ablation.py
W7_MODE=generate W7_GENERATOR=olmo3_7b  W7_USE_VLLM=1 python3 experiments/phase2/w7_h4_selection_ablation.py

# W7.3 on T4 HIGH_RAM: Verifier + geometry scoring -> deterministic S0, S1, S1b, S2, (S3) selection
W7_MODE=select W7_H3A_PASSED=1 python3 experiments/phase2/w7_h4_selection_ablation.py

# W7.4, W7.5a, W7.5b on H100: Strictly ONE 24B–32B judge per session
W5_TRACK=h4 W5_JUDGE=mistral_small_24b W5_SHARD=0 W5_NUM_SHARDS=1 python3 experiments/phase2/w5_h2_blind_adjudicate.py
W5_TRACK=h4 W5_JUDGE=olmo2_32b         W5_SHARD=0 W5_NUM_SHARDS=1 python3 experiments/phase2/w5_h2_blind_adjudicate.py
W5_TRACK=h4 W5_JUDGE=qwen3_32b         W5_SHARD=0 W5_NUM_SHARDS=1 python3 experiments/phase2/w5_h2_blind_adjudicate.py
```

## 5. SHA-256 Receipt & Manifest Verification

Every burst emits a `*_summary.json` receipt recording exact SHA-256 digests (`jsonl_sha256`, `features_jsonl_sha256`, or `selected_sha256`) alongside per-record `prompt_sha256` / `output_sha256` hashes. After syncing compact aggregate summaries into `results/phase2/`, verify every committed artifact against `results/phase2/manifest_sha256.json`:

```bash
python3 - <<'PY'
import hashlib, json
from pathlib import Path

manifest_path = Path("results/phase2/manifest_sha256.json")
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
artifacts = manifest["artifacts"]
for rel_path, meta in sorted(artifacts.items()):
    digest = hashlib.sha256((Path("results/phase2") / rel_path).read_bytes()).hexdigest()
    assert digest == meta["sha256"], f"SHA-256 mismatch for {rel_path}: {digest} != {meta['sha256']}"
print(f"Verified {len(artifacts)} SHA-256 artifact digests cleanly.")
PY
```

To check an individual burst JSONL file directly from the shell:

```bash
shasum -a 256 /path/to/burst_output.jsonl
```
