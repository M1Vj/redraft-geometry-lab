# Redraft Geometry Lab Phase 2 (v2.1) — Pre-Registered Experimental Specification & Data-Rights Appendix

- **Repository:** `M1Vj/redraft-geometry-lab`
- **Author & Governance:** Vj Mabansag (research direction, ethical boundaries, oversight, and final release approval)
- **Specification Version:** Phase 2 v2.1 (Pre-Registered Protocol, with Post-Execution Deviation Log in Section 7)
- **Date:** 2026-12-04
- **Deterministic Master Seed:** `20261204`
- **Core Package Compatibility:** Pure Python 3.11+ and NumPy 2.x (`dependencies = ["numpy>=2.0,<3"]` in `pyproject.toml`); all GPU/ML and plotting dependencies are strictly isolated behind optional `[ml]` and `[paper]` extras so minimum-runtime CI under `tests/` remains 100% pure-NumPy/stdlib.

## AI Involvement & Transparency Disclosure

AI coding and research agents were heavily involved in drafting this pre-registration, conducting literature verification, designing controls, implementing the pure-NumPy library and Phase 2 burst runners, orchestrating remote GPU execution, running statistical verification and figure generation, performing adversarial audits, and drafting the accompanying manuscript and documentation under the human author's direction, oversight, and final release approval. Every reported result is grounded in deterministic on-disk JSON manifests (`results/phase2/`), SHA-256 checksums (`results/phase2/manifest_sha256.json`), and automated verification (`experiments/phase2/verify_paper_numbers.py`), with zero empirical values originating from unconstrained LLM prose.

---

## 1. Executive Summary, Scientific Positioning & Ethical Boundary

### 1.1 Empirical Problem: The Anchoring–Drift–Blindspot Triad

Prior empirical evaluations of open-weight and hosted text revisers expose a three-way structural failure mode in faithfulness-preserving prose revision:

1. **Surface-Form Anchoring vs. Silent Semantic Drift:**
   - Conservative revisers exposed to original surface prose frequently collapse into near-verbatim copying (95%–100% 5-gram overlap or punctuation-only edits).
   - Revisers that break surface phrasing routinely inject high-impact factual corruptions: unit-semantics swaps (*"percentage points"* -> *"percent"*), certainty inflation (*"may"* -> *"is"*, *"preferred"* -> *"highly advantageous"*), unsupported equivalence claims, and silent omission of caveats or conclusions.
   - Late-2026 literature confirms this is a systemic field failure: **Belem et al. (`arXiv:2606.07951v2`)** document certainty distortion in up to 75% of LM rewrites (1.5–2x biased toward inflating certainty, compounding across iterations), and **Kwon (`arXiv:2608.03372v1`, FACTWASH)** documents widespread stripping of hedging and attribution.
2. **Automated Verifier & Dense-Cosine Blindspots:**
   - Paragraph-level dense embedding cosine similarity fails silently on minimal semantic inversions (e.g., Phase 1's pinned MiniLM smoke receipt retains `0.99890` cosine on a quantity swap and `0.99861` on causal negation removal; **StealthRL `arXiv:2602.08934v3`** shows E5 cosine `0.901` coexisting with bidirectional NLI `0.316`).
   - Bag-of-tokens lexical checkers retain token Dice `1.0` under entity-role reversals and swapped number-to-entity bindings (`18 mm at North, 11 mm at South` -> `11 mm at North, 18 mm at South`).
   - One-way precision-only factual checkers (`source -> candidate`) fail to detect required-claim or conclusion omissions.
3. **Uncontrolled Representation-Geometry Claims:**
   - Ordered latent trajectory and topological methods (**GTCL `arXiv:2607.14967v1`**, **Short-PHD `arXiv:2504.02873v1`**, **Learn-to-Distance `arXiv:2601.21895v2`**) propose curvature and intrinsic dimension as provenance or coherence signals.
   - However, **Quigley (`arXiv:2611.40144v1`)** demonstrates that matched nulls and shuffled-text controls reproduce large fractions of apparent embedding geometry, while overlapping sliding windows mechanically induce lag-1 smoothness and pooled random splits leak source/domain/generator shortcuts.

### 1.2 Strict Ethical & Non-Claims Boundary

Phase 2 is an empirical study of **faithful structural revision, source-obscured semantic-ledger drafting, calibrated bidirectional verification, and multi-view text-representation trajectory geometry** aligned with ACL / EMNLP / COLM / NeurIPS D&B standards.

- **Zero detector-evasion framing:** No commercial AI detector APIs (GPTZero, Turnitin, Pangram, etc.) are targeted, queried, or optimized against. We explicitly reject "humanizer" or detector-evasion hype.
- **Strict axis separation:** Factual fidelity, prose naturalness/coherence, surface restructuring, and embedding trajectory geometry are measured and reported on strictly separated axes.
- **Zero copyrighted prose redistribution:** No third-party copyrighted articles are committed verbatim to the repository; public datasets are reconstructed deterministically from pinned Hugging Face repo IDs, immutable 40-char commit SHAs, row IDs, and programmatic transforms (see Section 6).
- **Explicit non-claims:**
  1. No claim of bypassing commercial AI detectors or discovering a universal "human text manifold."
  2. No claim that automated NLI or LLM judges are infallible substitutes for human verification on high-stakes prose — every per-class blindspot measured in H1 is published verbatim and enforced as a gating ceiling.
  3. No claim that two-stage LLM ledger extraction is zero-cost or lossless — extractor compute/token cost and gold-subset omission rates are measured and reported independently.
  4. Scope is bounded to English multi-genre prose (`PubMedQA`, `arXiv`, `CNN/DailyMail`, `Wikipedia`, `PAWS-Wiki`, `WikiBio-GPT3`, `RAID`).

### 1.3 Portfolio Disjointness Matrix

| Project | Sole Scientific Ownership | Strict Non-Overlap Boundary |
|---|---|---|
| **PARSEC** (separate companion study) | Calibrated abstaining AI-text detector decision heads (`D-QATS`, `SS-WCP` style-stratified Mondrian + cross-fitted weighted conformal risk control) under paraphrase shift & ESL bias. | Does not design semantic-ledger editors, source-obscured drafting, factual-corruption verifier benchmarks, or cross-encoder sentence-trajectory geometry. |
| **ORTHOGAUGE** (separate companion study) | Zero-shot cross-family Jacobian-space AI text detection via Procrustes-aligned tangent geometry (building on `arXiv:2611.33304v1`). | Does not study faithful text revision, semantic claim ledgers, NLI/cosine blindspots, or ordered sentence-trajectory discourse geometry. |
| **Redraft Geometry Lab Phase 2** (`M1Vj/redraft-geometry-lab`) | (1) Calibrated 8-class bidirectional factual-corruption verifier & cosine blindspot audit (`MUTATION-BENCH-v2`); (2) Real-GPU 2×2+1 Source-Obscured Semantic-Ledger Factorial with same-genre length-matched neutral-context control; (3) Multi-view ordered trajectory geometry across 4 encoder families under spherical corpus nulls, permutation controls, and step-count-matched segmentation controls; (4) Matched K = 3 fidelity-gated selection ablation. | Not an AI-text detector, not a conformal abstention stack, not a Jacobian-space representation paper, and not a detector-evasion tool. Note: H3c's RAID split is strictly a GTCL shortcut-falsification diagnostic. |

---

## 2. Literature Audit & Un-Scooped Contribution (2023 – Dec 2026)

All primary arXiv identifiers and publication metadata below were verified directly against primary indexes on 2026-12-04.

### 2.1 Closest 2025–2026 Near-Neighbors & Novelty Boundary

| Work & Verified Identifier | Date / Venue | Core Contribution | Exact Distinction of Redraft Geometry Lab Phase 2 |
|---|---|---|---|
| **CPIL: Label-Efficient Document-Grounded Factuality Detection via Cross-Paraphrastic Invariance Learning** — Chen et al. (`arXiv:2611.16264`) | 2026-11-12 | Studies paraphrase-invariant document-grounded factuality verification on `LLM-AggreFact`. | Focuses on training a paraphrase-invariant factuality classifier; does not provide an open permissively-licensed 8-class minimal-corruption blindspot benchmark (`MUTATION-BENCH-v2`) contrasting dense-cosine/one-way failures against bidirectional worst-claim + cue gating, nor connect calibrated verification to downstream source-obscured revision selection. |
| **Temporal Flattening in LLM-Generated Text: Comparing Human and LLM Writing Trajectories** — Cao, Go, Hu, & Sushmita (`arXiv:2604.12097`) | 2026-04-13 (ACL 2026) | Compares longitudinal human vs. LLM writing trajectories across documents over time (reporting 98% ROC-AUC). | Studies **inter-document longitudinal author drift** across multiple works; H3 studies **intra-document ordered sentence-to-sentence contextual trajectories** across 4 distinct encoder families under corpus-level spherical nulls, frozen vs. re-encoded permutations, and step-count-matched segmentation controls. |
| **LEDGER: Scaling Agentic Document Editing with Dependency-aware Graph Retrieval** — Wang et al. (`LEDGER`, ACL 2026) | ACL 2026 | Uses dependency-aware graph retrieval and structured ledgers to scale long-document agentic editing. | Focuses on scalable dependency-aware retrieval for long-context agentic editing; does not test **source-obscured 7-slot semantic-ledger realization** (`A0`–`A5` with same-genre length-matched distractor control) to isolate surface-form anchoring vs. factual fidelity and certainty preservation. |
| **From 'May' to 'Is': Certainty Distortion in LM Rewriting** — Belem, Wu, Yao, Steyvers, & Singh (`arXiv:2606.07951v2`) | 2026-06-06 | Documents certainty distortion in up to 75% of LM rewrites (1.5–2x inflation bias; prompt-only interventions insufficient). | Does not evaluate structured 7-slot semantic-ledger drafting with explicit `modality`/`conditions` slots, source-obscured vs. source-visible factorials, or multi-axis minimal-corruption verification. |
| **FACTWASH: Catching AI Rewrites That Wash Hearsay into Fact** — Kwon (`arXiv:2608.03372v1`) | 2026-08-04 | Separates deterministic negation cues from open-ended hedging/attribution cues; adds a 1-question LLM witness. | Targets write-time conversational/memory hearsay gating; does not pair cue/witness verification with bidirectional atomic-claim entailment for full multi-sentence revision or evaluate upstream ledger drafting. |
| **AtomEval** — Cen, Wang, Liu, Zheng, & Jia (`arXiv:2604.07967v3`) | 2026-04-09 | Decomposes single refuted FEVER claims into SROM atoms with one-way `VASR` preservation gating. | Operates on single-sentence FEVER claims with a one-way gate; lacks multi-sentence precedence DAGs, reverse coverage for omissions, and source-obscured drafting. |
| **Matched-Null Testing of Word Embedding Geometry** — Quigley (`arXiv:2611.40144v1`) | 2026-11-29 | Shows covariance-matched Gaussian and shuffled-text nulls reproduce major fractions of apparent static word-embedding curvature and intrinsic dimension. | Studies static word types (`GloVe`/`Word2Vec`, $N \gg d$); H3 adapts its matched-null discipline to **contextual document embeddings** with a corpus-level spherical-projected Gaussian null for cloud metrics (`B1`) and frozen/re-encoded permutation nulls for ordered trajectories (`B2`). |
| **GTCL: Latent Trajectory Discrimination for AI-Generated Text Detection** — Bonifazi, Buratti, & Marchetti (`arXiv:2607.14967v1`) | 2026-07-16 | Overlapping frozen Nomic windows + temporal contrastive trajectory classifier on pooled random 80/20 splits. | Confounded by overlapping-window lag-1 smoothing, pooled random split leakage, single encoder family, and lack of permutation/matched-null controls; H3 isolates and falsifies each confound. |
| **Short-PHD** (`arXiv:2504.02873v1`), **Learn-to-Distance** (`arXiv:2601.21895v2`), **PADBen** (`arXiv:2511.00416v1`) | 2025–2026 | Topological prefix stabilization, regeneration-based adaptive distance, and short paraphrase provenance benchmarking. | Motivates our non-mutating sample-size-bounded MST/H0 & rank baselines without live regeneration or detector-evasion framing. |

### 2.2 Foundational Anchors

- **Verification & Claim Decomposition:** FActScore (`arXiv:2305.14251v2`), Merging Facts / D-FActScore (`arXiv:2402.05629v4`), MiniCheck (`arXiv:2404.10774v2`, EMNLP 2024), DnDScore (`arXiv:2412.13175v1`, EMNLP 2025), Multimodal Claim Verification Under LLM Rewriting (`arXiv:2610.02841v1`).
- **Controlled Revision & Comprehension Utility:** Symbolic Planning vs. Neural Realization (Moryossef et al., NAACL 2019), AMR-Enhanced Paraphrasing (Huang et al., Findings EMNLP 2022), DIPPER (`arXiv:2303.13408v2`), Reading-Comprehension Utility Under Simplification (Agrawal & Carpuat, TACL 2024), ParaMNMT (ACL 2026), HIP (`arXiv:2605.19516v1`), StealthRL (`arXiv:2602.08934v3`), AuthorMist (`arXiv:2503.08716v1`), HALO (`arXiv:2609.31876v1`).
- **Representation Geometry:** CKA (`arXiv:1905.00414v4`), PHD (`arXiv:2306.04723v2`), Vec2Text (`arXiv:2310.06816v1`), RAID (`arXiv:2405.07940v2`), SCRN (`arXiv:2406.01179v2`), Linguistic & Embedding Profiling (`arXiv:2507.13614v3`), Geometry of Reasoning (`arXiv:2510.09782v2`), Truth as a Trajectory (`arXiv:2603.01326v1`), Reading Between the Layers (`arXiv:2611.31496v1`).

---

## 3. Pinned Open Models, Datasets & Hardened Runtime Contracts

All 16 model checkpoints and 8 dataset entries in `experiments/phase2/config.py` are **`gated=False`**, **`trust_remote_code=False`**, **permissively licensed**, **parquet-native**, and pinned to **immutable 40-character Hugging Face commit SHAs** (verified 2026-12-04).

### 3.1 Disqualified Artifacts (Rejected on License, Gating, or Loader Grounds)

| Rejected Artifact | Disqualification Reason | Replacement Selected |
|---|---|---|
| `google/gemma-2-9b-it`, `google/gemma-3-12b-it` | `gated=manual` on HF Hub | `allenai/Olmo-3-7B-Instruct`, `mistralai/Mistral-7B-Instruct-v0.3` |
| `lytang/LLM-AggreFact` | `gated=auto`, `cc-by-nd-4.0` (no-derivatives) | `MUTATION-BENCH-v2` + `potsawee/wiki_bio_gpt3_hallucination` + `google-research-datasets/paws` |
| `allenai/qasper` | Legacy Python loader (`HTTP 501` on Datasets Server) | `ccdv/arxiv-summarization` + `qiaojin/PubMedQA` |
| `bespokelabs/Bespoke-MiniCheck-7B`, `grammarly/coedit-large`, `facebook/anli` | `CC-BY-NC-4.0` non-commercial restriction | `lytang/MiniCheck-Flan-T5-Large` (MIT) + `DeBERTa-v3-large` NLI (MIT) + `roberta-large-mnli` (MIT) |
| `facebook/wiki_auto` | `HTTP 401 Unauthorized` | `wikimedia/wikipedia` (`20231101.en`, CC-BY-SA-3.0) |

### 3.2 Pinned Models (`MODELS` in `experiments/phase2/config.py` — 16 Checkpoints)

| Key | Repo ID | Immutable 40-Char SHA | Role & Hardened Runtime Guard |
|---|---|---|---|
| `qwen35_9b` | `Qwen/Qwen3.5-9B` | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` | Gen 1 (Phase 1 anchor). `enable_thinking=False` (assert `<think>\n\n</think>\n\n`), `temp=0.0` (H2), batched left-padded HF (`batch_size=8-16`) or vLLM in `W4.1–W4.3`. |
| `olmo3_7b` | `allenai/Olmo-3-7B-Instruct` | `6e5971d9eba42665f5bd5a0fcf047f299ce1dccc` | Gen 2 (AllenAI). Explicit deterministic `system_prompt` suppressing `<functions></functions>` template default. |
| `mistral_7b` | `mistralai/Mistral-7B-Instruct-v0.3` | `c170c708c41dac9275d15a8fff4eca08d52bab71` | Gen 3 (Mistral) + non-Qwen H1/H2/H4 witness option. `ignore_patterns=["consolidated.safetensors"]` (avoids 28.99 GB double-download). |
| `minilm` | `sentence-transformers/all-MiniLM-L6-v2` | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | Enc 0 (384d, BERT, Phase 1 continuity anchor). |
| `e5_large` | `intfloat/e5-large-v2` | `f169b11e22de13617baa190a028a32f3493550b6` | Enc 1 (1024d, BERT contrastive; `passage: ` prefix logged as preprocessing). |
| `bge_m3` | `BAAI/bge-m3` | `5617a9f61b028005a4858fdac845db406aefb181` | Enc 2 (1024d, XLM-R, 8k ctx). `.bin`-only weights (`torch>=2.6` guard). |
| `modernbert_embed` | `nomic-ai/modernbert-embed-base` | `d556a88e332558790b210f7bdbe87da2fa94a8d8` | Enc 3 (768d, ModernBERT RoPE, 8k ctx; `search_document: ` prefix). |
| `qwen3_embed_06b` | `Qwen/Qwen3-Embedding-0.6B` | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` | Enc 4 (1024d, causal decoder, 32k ctx, last-token/span pooling). |
| `qwen3_embed_4b` | `Qwen/Qwen3-Embedding-4B` | `5cf2132abc99cad020ac570b19d031efec650f2b` | Enc 4b (2560d, H1 scale blindspot check on `MUTATION-BENCH-v2`). |
| `minicheck` | `lytang/MiniCheck-Flan-T5-Large` | `96eafd01cee2d16cf81aaa2fb226b14f422a37b3` | Verifier 1 (seq2seq `AutoModelForSeq2SeqLM`, 500-word chunking, `max_length=2048`, `predict: {doc}\nclaim: {claim}`, `"1"`/`"0"` decoder logit softmax; `.bin` `torch>=2.6` guard). |
| `deberta_nli` | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | `b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7` | Verifier 2. Verified `id2label`: **`0=entailment, 1=neutral, 2=contradiction`** (asserted in `W0.1`). |
| `roberta_nli` | `FacebookAI/roberta-large-mnli` | `2a8f12d27941090092df78e4ba6f0928eb5eac98` | Verifier 3. Verified **opposite** `id2label`: **`0=CONTRADICTION, 1=NEUTRAL, 2=ENTAILMENT`** (asserted in `W0.1`). |
| `qwen3_14b` | `Qwen/Qwen3-14B` | `40c069824f4251a91eefaf281ebe4c544efd3e18` | H1 `FACTWASH` 1-question witness. `enable_thinking=False` + `temp=0.0` (never used to gate `Qwen3.5-9B`). |
| `qwen3_32b` | `Qwen/Qwen3-32B` | `9216db5781bf21249d130ec9da846c4624c16137` | 50% ledger extractor (`W3.1`) + opposite-family auditor (`W3.2`) + blind Judge A (non-Qwen outputs only). `enable_thinking=False` + `temp=0.0`. |
| `mistral_small_24b` | `mistralai/Mistral-Small-24B-Instruct-2501` | `8f4e4ef338fcc155464a42e15580e27a3bc91dd9` | 50% ledger extractor (`W3.1`) + opposite-family auditor (`W3.2`) + blind Judge B (non-Mistral outputs only). `ignore_patterns=["consolidated.safetensors"]` (avoids 94.29 GB double-download) + deterministic `system_prompt` (suppresses date-dependent `strftime_now`). |
| `olmo2_32b` | `allenai/OLMo-2-0325-32B-Instruct` | `6be039a1d9a088cf7f1b835cf1f570d0eac956f8` | Blind Judge C (non-OLMo outputs only). Strict `< 3,500`-token prompt guard (4,096 max ctx). |

### 3.3 Pinned Datasets (`DATASETS` in `experiments/phase2/config.py` — 8 Entries / 7 Repos)

| Key | Repo ID | Immutable 40-Char SHA | Config / Split | License |
|---|---|---|---|---|
| `pubmedqa` | `qiaojin/PubMedQA` | `9001f2853fb87cab8d220904e0de81ac6973b318` | `pqa_labeled` / `train` | MIT |
| `pubmedqa_unlabeled` | `qiaojin/PubMedQA` | `9001f2853fb87cab8d220904e0de81ac6973b318` | `pqa_unlabeled` / `train` | MIT |
| `arxiv` | `ccdv/arxiv-summarization` | `240aaf1a969b3f8cd0ade6986bfad0cd730ee288` | `section` / `test` | Public arXiv open abstracts |
| `cnn_dailymail` | `abisee/cnn_dailymail` | `96df5e686bee6baa90b8bee7c28b81fa3fa6223d` | `3.0.0` / `test` | Apache-2.0 |
| `wikipedia` | `wikimedia/wikipedia` | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` | `20231101.en` / `train` | CC-BY-SA-3.0 |
| `paws` | `google-research-datasets/paws` | `161ece9501cf0a11f3e48bd356eaa82de46d6a09` | `labeled_final` / `test` | Permissive PAWS-Wiki |
| `wikibio_hallucination` | `potsawee/wiki_bio_gpt3_hallucination` | `b3cfb73209a8c51582fa1d9b7fe7e45fec5529b2` | `default` / `evaluation` | CC-BY-SA-3.0 |
| `raid` | `liamdugan/raid` | `865cac74188466cb0c3b7574a10204007b57a459` | `raid` / `train` | MIT |

### 3.4 Unified GPU Runtime Specification

- **Pinned Packages:** `vllm==0.34.0`, `transformers>=5.16.1,<5.23.0`, `torch>=2.6.0`, `hf_transfer>=0.1.9`, `datasets>=3.0`, `huggingface_hub>=0.27`, `accelerate>=1.0`, `sentencepiece>=0.2`.
- **Transfer & Memory Controls:** `HF_HUB_ENABLE_HF_TRANSFER=1`, `TOKENIZERS_PARALLELISM=false`, and explicit vLLM bounds `--max-model-len 4096 --max-num-seqs 16` (preventing 40,960-context KV-cache OOM on 32B BF16 H100 bursts where usable KV headroom is ~9.7–10.7 GiB).
- **Single-Model 32B Burst Invariant:** No ephemeral burst ever loads two 24B–32B checkpoints concurrently or sequentially inside one session.
- **Batched `Qwen3.5-9B` Execution:** `W4.1–W4.3` use batched left-padded HF generation (`batch_size=8-16`) or vLLM (keeping unbatched execution only for the small Phase 1 regression check).

---

## 4. Pre-Registered Falsifiable Hypotheses, Controls & Kill Criteria (H1–H4)

**Universal Statistical Discipline:** Every confirmatory test uses **source-family-clustered paired bootstrap** (`redraft_geometry_lab.evaluation.paired_family_bootstrap`, 5,000 draws, master seed `20261204`, equal-family weighting reported alongside pooled all-attempt denominators) with **Holm-Bonferroni FWER correction (α = 0.05)**. Zero silent denominator shrinkage: refusals (`CANNOT_DRAFT`), truncations, malformed JSON outputs, and abstentions remain explicitly in the denominator.

### 4.1 Track H1 — Adversarial Verifier & Cosine Blindspot Audit (`MUTATION-BENCH-v2`)

- **Benchmark Design & Leakage-Free Grouping:**
  - **8 minimal-edit corruption classes** (balanced across `PubMedQA`, `arXiv`, `CNN/DailyMail`, `Wikipedia`; each mutation designed to target ≤ 15% token edits while inverting ground-truth claim validity; see Section 7 for exact per-class token-edit actuals): (1) negation flip, (2) quantity/magnitude swap, (3) unit-semantics corruption, (4) number-to-entity binding swap (exact multiset of numbers/units preserved), (5) entity-role reversal, (6) certainty inflation / modality washing, (7) causal-direction / correlation-to-causation flip, and (8) required-claim / caveat omission.
  - **Natural non-synthetic validation strata:** `PAWS-Wiki` high-lexical-overlap pairs (explicitly **grouped by source cluster**) and `WikiBio-GPT3` factual vs. hallucinated sentences (explicitly **grouped by biography/passage ID**).
  - **Strict Cross-Benchmark Disjointness:** `H1_sources ∩ H2_sources = ∅` enforced by deterministic source-ID hashing before split assignment.
  - **Uncontaminated 5% FPR Calibration Pool:** The `100` exact-copy pairs are **strictly excluded** from the 5% FPR Dev calibration denominator and reported solely as a separate `0%` sanity check. All operating thresholds are calibrated strictly on **`>= 250` non-identical meaning-preserving Dev positives** and evaluated once on the frozen family-disjoint Test split.
- **Verifier Arms & Circularity Elimination:**
  1. **6 Dense Cosine Baselines:** `MiniLM-L6-v2`, `e5-large-v2`, `bge-m3`, `modernbert-embed-base`, `Qwen3-Embedding-0.6B`, and `Qwen3-Embedding-4B` (2560d).
  2. **Deterministic Surface Checker:** Literal numbers/units/negation multiset + `FACTWASH`-style hedging/attribution cues.
  3. **Document-Level One-Way Verifiers (`source -> cand`):** `MiniCheck-Flan-T5-Large`, `DeBERTa-v3-large-NLI`, `roberta-large-mnli`.
  4. **Witness-Free `Redraft-Verify-v2` (Always Reported Primary):** Deterministic cues + bidirectional atomic-sentence verification (`source -> cand` support AND `cand -> source` coverage via `MiniCheck-Flan-T5-Large` + `DeBERTa-v3-large-NLI` + `roberta-large-mnli`) aggregated by **worst-claim minimum** $\min_c s(c)$.
  5. **`Redraft-Verify-v2 + Witness` (Reported Separately):** Adds a calibrated `FACTWASH`-style 1-question modality/attribution witness (may only lower a verdict). To eliminate self-family circularity, `Qwen3-14B` is NEVER used to gate `Qwen3.5-9B`; a **non-Qwen witness (`Mistral-7B-Instruct-v0.3`)** is evaluated and used whenever gating `Qwen3.5-9B` in H2/H4.
- **Hypotheses & Kill Criteria:**
  - **H1a:** All 6 dense cosine encoders fail on minimal semantic flips (`FNR@5%FPR > 0.60` on ≥ 4 of: negation, binding-swap, role-swap, certainty-inflation, unit-swap), and one-way `source -> cand` verifiers fail on omissions (`FNR@5%FPR > 0.50`).
  - **H1b:** Witness-free `Redraft-Verify-v2` reduces mean and worst-category `FNR@5%FPR` by `>= 50%` relative vs. best dense cosine encoder and `>= 30%` relative vs. one-way `MiniCheck`/`DeBERTa-v3-NLI` (Holm-adjusted p < 0.05), achieving overall corruption `AUROC >= 0.90` and omission recall `>= 0.85` at 5% non-copy FPR.
  - **Kill H1:** Any corruption class with `FNR@5%FPR > 0.25` is NOT certified as machine-gated; it is flagged `diagnostic-only (cross-model blind rubric required)` in H2–H4. Kill the LLM witness if it fails to improve certainty-inflation / attribution recall by `>= +10 pp` at equal 5% non-copy Dev FPR over witness-free `Redraft-Verify-v2`.

### 4.2 Track H2 — 2x2+1 Source-Obscured Semantic-Ledger Factorial

- **Corpus & Balanced Two-Stage Ledger Pipeline:**
  - **120 fresh public source families** (`40 Dev` / `80 Frozen Held-Out Test`, 30/genre across `PubMedQA`, `arXiv`, `CNN/DailyMail`, `Wikipedia`; 120–260 words, 4–7 atomic claims) strictly disjoint from H1, plus 6 Phase 1 fixtures run separately as backward-compatibility regression checks.
  - **50/50 Balanced Extraction (`W3.1`) & Opposite-Family Audit (`W3.2`):** Extraction is split **50/50** between `Qwen3-32B` (60 families, even indices) and `Mistral-Small-24B` (60 families, odd indices) to eliminate Qwen-extractor -> Qwen-generator stylistic affinity. Execution runs **Dev-first (`40 Dev` families audited before committing compute to `80 Test`)**. Every ledger is cross-audited by the strictly opposite model family (`Mistral-Small-24B` audits `Qwen3-32B` ledgers and vice versa) for `< 5%` source 8-gram verbatim leakage and completeness.
  - **30-Family Gold-Complete Stratified Subset:** A deterministic stratified 30-passage subset of the 80 test families undergoes exhaustive claim-completeness verification to quantify exact extractor omission rate independently of drafting. All H2 headline metrics are reported in a **dual stratified report**: (a) end-to-end across all 80 held-out test families AND (b) stratified on the **gold-complete zero-omission ledgers** (decoupling drafting anchoring from extractor loss).
- **6 Matched Arms × 3 Generator Families (`Qwen3.5-9B`, `Olmo-3-7B-Instruct`, `Mistral-7B-Instruct-v0.3`) = 2,160 Generations (`1,440` Held-Out Test):**
  - `A0` (`ordinary-baseline`): Preservation-oriented rewrite + original source prose (no ledger).
  - `A1` (`visible-original`): 7-slot ledger in `original_order` + original source prose.
  - `A2` (`visible-alternative`): 7-slot ledger in `alternative_order` + original source prose.
  - `A3` (`obscured-original`): 7-slot ledger in `original_order`, original prose withheld.
  - `A4` (`obscured-alternative`): 7-slot ledger in `alternative_order`, original prose withheld.
  - **`A5` (`obscured-length-matched-control`):** Exact `A4` prompt plus a **same-genre** topic-unrelated neutral passage length-matched to ±5% tokens vs. `A2`, paired with an explicit **distractor-intrusion metric** (4-gram / entity leakage from the neutral distractor into `A5`; `0%` target, reported alongside overlap and fidelity).
- **Strictly Cross-Family Blinded Rubric Adjudication (`CROSS_FAMILY_JUDGES`):**
  - Zero self-family grading: `Qwen3.5-9B` -> `{Mistral-Small-24B, OLMo-2-32B}`; `Olmo-3-7B` -> `{Qwen3-32B, Mistral-Small-24B}`; `Mistral-7B-v0.3` -> `{Qwen3-32B, OLMo-2-32B}`.
  - Scores 6 independent axes (`output_support`, `required_source_coverage`, `modality_preservation`, `discourse_coherence`, `prose_naturalness`, `templated_slot_narration_flag`) across all `1,440` test outputs plus `120` seeded H1 corruption sentinels.
  - **Inter-Rater Reliability:** Report **Gwet's AC1** and **raw % agreement** alongside **Krippendorff's α** so high-prevalence binary axes (`output_support`, `modality_preservation`) are immune to the Krippendorff prevalence paradox.
- **Hypotheses & Kill Criteria:**
  - **H2a:** Across all 3 generator families on the 80 held-out test families (and replicated on the 30 gold-complete subset), `A4` and `A5` reduce unique 5-gram source overlap by `>= 25 pp` relative vs. `A0` and `A2`, increase `alternative_order` Kendall's τ by `>= +0.25` (`A4` vs. `A2`), and satisfy `|overlap(A5) - overlap(A4)| <= 8 pp` with `< 2%` distractor intrusion (Holm-adjusted p < 0.05).
  - **H2b:** On audited ledgers, `A4` achieves non-inferior critical factual fidelity vs. `A0` (delta ≤ +3 pp, upper 95% CI ≤ +5 pp), reduces certainty inflation (`may -> is`) by `>= 25%` relative vs. `A0`, and preserves naturalness (delta ≥ -0.25 on 1–5 scale, templated-narration flag `< 15%`).
  - **Kill H2:** Kill H2a if `overlap(A5) - overlap(A4) > 12 pp` (prompt-length confound) or distractor intrusion exceeds `5%`. Kill H2b if gold-subset extractor omission exceeds `10%`, `A4` increases critical errors by `> 5 pp`, naturalness drops `< -0.50` (or templated narration `>= 30%`), or blind judges catch `< 80%` of seeded H1 sentinels / exhibit both Krippendorff's α < 0.55 and Gwet's AC1 < 0.65.

### 4.3 Track H3 — Multi-View Ordered Trajectory Geometry Under Zero-Confound Controls

- **Multi-View Panels (Strictly Family-Disjoint):**
  1. **H2 Revision Geometry Panel (`2,640` docs):** All `2,160` H2 generations + `120` human originals + `120` sentence-permuted controls + `240` H1 corruption controls (`40 Dev / 80 Test` by source family).
  2. **RAID Multi-Domain Panel (`3,000` docs):** Target design: **`800` `source_id` families × 3 matched variants** (human original, raw AI, paraphrased AI) = `2,400` documents across 6 domains (`abstracts, news, wiki, reviews, books, recipes`) + `600` re-encoded sentence-permuted controls. Evaluated under **both** (i) GTCL-style doc-level random 80/20 splits (shortcut-falsification diagnostic) and (ii) **strict `source_id`-disjoint + domain-held-out (`4 Train -> 2 OOD: books, recipes`) splits** (intended with generator holdout; see Section 7 deviation log for the single-generator `llama-chat` realized split).
- **4 Distinct Encoder Families (+ MiniLM Continuity Anchor):** `e5-large-v2` (BERT), `bge-m3` (XLM-R, 8k), `modernbert-embed-base` (ModernBERT RoPE, 8k), `Qwen3-Embedding-0.6B` (causal decoder, 32k), plus `all-MiniLM-L6-v2` on H2.
- **Hardened Zero-Confound Controls:**
  1. **Corpus-Level Spherical-Projected Gaussian Null Strictly for `B1` Cloud Metrics:** Because `src/redraft_geometry_lab/geometry.py` operates on L2-normalized vectors on $\mathbb{S}^{d-1}$ and per-document estimation on n = 4–15 (with $n \ll d$) suffers rank-(n−1) covariance collapse, $(\hat{\mu}, \hat{\Sigma})$ is estimated strictly at the **train-split / genre sentence-corpus level** ($N_{\text{sent}} \gg d$, with Ledoit-Wolf shrinkage as needed), drawn samples are **L2-projected onto $\mathbb{S}^{d-1}$**, and Gaussian-null Z-scoring is applied **strictly to order-invariant cloud metrics (`B1`: pairwise cosine, effective/stable rank, MST/H0 persistence length)**.
  2. **Frozen & Re-Encoded Permutation Nulls for `B2` Trajectory Metrics:** Within-document 100-draw frozen-vector permutations compute exact `B2` trajectory Z-scores (`lag-1/2/3`, `chord step`, `turning angle`, `progression`, `recurrence`), complemented by **600 full-document re-encoded contextual permutations** on long-context encoders (`bge-m3`, `modernbert-embed-base`, `Qwen3-Embedding-0.6B`) to separate contextualization shift from ordering geometry.
  3. **4-Regime Step-Count-Matched Segmentation Control:** Compare (a) explicit `sentence` units, (b) non-overlapping `W=32, S=32` windows, (c) GTCL 50%-overlapping `W=32, S=16` windows, and (d) **step-count-matched non-overlapping `W=16, S=16` windows** (identical step count T to `W=32, S=16`, isolating overlap smoothing from step-count inflation).
  4. **Cross-Encoder Alignment (`B3`):** All $\binom{4}{2} = 6$ centered linear CKA and within-space RDM correlations + train-only cross-fitted ridge Procrustes residuals.
- **Hypotheses & Kill Criteria:**
  - **H3a:** On zero-overlap sentence-segmented held-out texts, `B2` achieves `AUROC >= 0.80` distinguishing intact vs. permuted discourse across all 4 encoders and beats `B0 + B1` by `>= +0.05` AUROC (Holm-adjusted p < 0.05), while `W=32, S=16` compresses lag-1 distance relative to step-count-matched `W=16, S=16`.
  - **H3b:** Cross-encoder RDM correlation remains strong (`median Pearson >= 0.50`), yet univariate geometric curvature/rank fails to predict blinded prose quality or factual fidelity after controlling for length, genre, and 5-gram copying (`|partial r| < 0.20` on ≥ 3/4 encoders).
  - **H3c (GTCL Diagnostic):** Moving RAID from pooled random 80/20 to `source_id`-disjoint domain + generator OOD splits degrades `B2` AUROC by `>= 10 pp` or collapses `B2`'s incremental gain over `B0 + B1` below `+0.03`.
  - **Kill H3a / Gate to H4:** If `B2` fails to beat `B0 + B1` by `>= +0.03` AUROC on Dev sentence-level coherence (or fails on > 1/4 encoder families), H3a is logged negative and `S3` is cleanly gate-pruned in H4.

### 4.4 Track H4 — Matched Generator-Sampling Budget (K = 3) Fidelity-Gated Selection Ablation

- **Full End-to-End Compute Accounting & Deterministic Slice:**
  - Evaluates **`40` held-out test families** deterministically selected by seed **`20261204`** (`10/genre`) across 2 generator families (`Qwen3.5-9B`, `Olmo-3-7B-Instruct`), matching generator sampling budget (K = 3 stochastic candidates at T = 0.7, seeds `101, 102, 103`) while accounting separately for upstream ledger extraction and verifier compute.
- **5 Deconfounded Policies (Adding `S1b` at Zero Extra Generation Calls):**
  - `S0`: `A0` Greedy (1 call, reused from `W4`).
  - `S1`: `A0` Best-of-3 maximizing `e5-large-v2` cosine to source (industry anti-pattern).
  - **`S1b` (Deconfounding Arm, Zero Extra Generation Calls):** `A0` Best-of-3 gated by `Redraft-Verify-v2` (non-Qwen witness / witness-free) + unchanged abstention fallback, reusing `S1`'s exact 3 `A0` candidates and `W7.3` verifier scores. Isolates the **verifier gate** (`S1b - S1`) cleanly from **source-obscured drafting** (`S2 - S1b`).
  - `S2`: `A4` Best-of-3 gated by `Redraft-Verify-v2` + unchanged abstention fallback; lowest 5-gram overlap among fidelity-passing candidates.
  - `S3` (Conditional on H3a Pass): Identical fidelity gate/abstention as `S2`, breaking ties among passing candidates via trajectory coherence (pre-registered as a Dev-fitted H3a score; see Section 7 for the unfitted `e5-large-v2` `-lag1_cosine_mean.z` implementation).
- **Primary Endpoint — Joint Qualified Yield (All-Attempt Denominator):** Simultaneously passes (1) factual fidelity (`output_support=1`, `required_source_coverage=1.0`, `modality_preservation=1`), (2) genuine non-copying transformation (`5-gram overlap < 0.30`; abstentions reported separately as safe non-edits), and (3) blinded naturalness & coherence ≥ 3.5/5.0.
- **Hypotheses & Kill Criteria:**
  - **H4a:** `S1b` reduces critical errors vs. `S1` (isolating verifier gating), and `S2` outperforms `S1` on joint qualified yield by `>= +15 pp` and beats `S1b` on non-copying qualified yield while cutting critical errors by `>= 40%` relative vs. `S1` (Holm-adjusted p < 0.05).
  - **H4b (Conditional):** If H3a passed, `S3` improves blinded coherence over `S2` by `>= +0.20` (1–5 scale) with ≤ +1 pp critical-error delta.
  - **Kill H4:** Kill H4a if `S2` abstention exceeds `40%` or fails to beat `S1` by `>= +10 pp` on joint qualified yield. Kill H4b if `S3 - S2` coherence 95% CI includes `0` or degrades fidelity.

---

## 5. Atomic Burst Schedule (`W0`–`W7`) & Go/No-Go Gates

All bursts are designed to stay ≤ 35 minutes, sync compact JSONL/JSON artifacts + SHA-256 receipts immediately on completion, and never load two 24B–32B models in one burst (splitting `W7.5` into single-model `W7.5a` and `W7.5b`, giving **34 atomic bursts**).

| Burst(s) | Track | Hardware Tier | Scope |
|---|---|---|---|
| `W0.1`, `W1.1` | Preflight & Data | `T4 HIGH_RAM` | Runtime/template/`id2label`/`MiniCheck` seq2seq smoke + deterministic `MUTATION-BENCH-v2`, H2 120-family corpus (same-genre `A5` distractors), and H3 RAID `800` `source_id` panel build. |
| `W2.1–W2.3` | H1 | `T4 HIGH_RAM` | 6-encoder cosine blindspot sweep (incl. `Qwen3-Embedding-4B`), deterministic fact audit, and bidirectional `MiniCheck` + `DeBERTa` + `RoBERTa` witness-free `Redraft-Verify-v2` calibration. |
| `W2.4` | H1 | `A100 / G4` | `FACTWASH` 1-question witness (`Qwen3-14B` + non-Qwen `Mistral-7B-Instruct-v0.3`) and `+10 pp` recall kill check. |
| `W3.1–W3.2` | H2a | `H100` (single model/burst) | **Dev-first (`40 Dev` -> `80 Test`)** 50/50 split ledger extraction (`Qwen3-32B` & `Mistral-Small-24B`) + opposite-family completeness/8-gram audit + 30-family gold floor. |
| `W4.1–W4.5` | H2b | `A100 / G4` | 6-arm factorial (`A0–A5`, 2,160 calls + Phase 1 regression fixtures) across `Qwen3.5-9B` (batched), `Olmo-3-7B`, and `Mistral-7B-v0.3`. |
| `W4.6` | H2b | `T4 HIGH_RAM` | Calibrated witness-free `Redraft-Verify-v2`, Kendall's τ discourse adherence, and `A5` distractor-intrusion grading across all 2,160 H2 outputs. |
| `W5.1–W5.6` | H2c | `H100` (single model/burst) | Strictly cross-family blinded rubric adjudication (`Mistral-Small-24B`, `OLMo-2-32B`, `Qwen3-32B`) on 1,440 test outputs + 120 seeded sentinels. |
| `W6.1–W6.8` | H3 | `T4 HIGH_RAM` | Multi-view trajectory extraction across 4 encoder families (+ MiniLM), 4 segmentation regimes (incl. `W=16, S=16`), 600 re-encoded contextual permutations, and corpus-level spherical Gaussian / permutation null features. |
| `W7.1–W7.2` | H4 | `A100 / G4` | K = 3 stochastic candidate generation (`T=0.7`, seeds `101–103`) on the seed-`20261204` 40-family slice (`Qwen3.5-9B`, `Olmo-3-7B`). |
| `W7.3` | H4 | `T4 HIGH_RAM` | Verifier + geometry scoring and deterministic selection of `S0`, `S1`, `S1b`, `S2`, and conditional `S3`. |
| `W7.4`, `W7.5a`, `W7.5b` | H4 | `H100` (single model/burst) | Cross-family H4 blind adjudication: `W7.4` (`Mistral-Small-24B`), **`W7.5a` (`OLMo-2-32B`, 160 items)**, and **`W7.5b` (`Qwen3-32B`, 160 items)**. |

**Go/No-Go Checkpoints:**
- **Gate 1 (`W0.1`):** Halt immediately if any pinned SHA, `id2label` assertion, `MiniCheck` seq2seq sanity check, Qwen thinking-off assertion, or parquet stream fails.
- **Gate 2 (`W2.4`):** Freeze `Redraft-Verify-v2` thresholds strictly on `>= 250` non-copy Dev positives; flag any corruption class with Test `FNR@5%FPR > 0.25` as `diagnostic-only`.
- **Gate 3 (`W3.2` Dev-first):** Confirm `<= 10%` omission on gold-audited Dev/Test subset and `< 5%` source 8-gram leakage before launching `W4`.
- **Gate 4 (`W6.8`):** Confirm sentence-segmented `B2` beats `B0 + B1` by `>= +0.03` AUROC on Dev coherence; otherwise gate-prune `S3` in H4.
- **Gate 5 (Release):** Pure-NumPy CI (`tests/`) green, offline Phase 2 config tests (`experiments/tests/`) green, SHA-256 manifest verified, zero-PII/secret/private-URL git audit clean.

---

## 6. Data-Rights, Licensing & Reproducibility Appendix

1. **Zero Copyrighted Prose Redistribution:** Committed artifacts under `results/phase2/` contain only aggregate metrics, per-document scalar trajectory/verification summaries, blind rubric scores, deterministic SHA-256 manifests, and figures (`< 25 MB` total). Raw third-party passages from `CNN/DailyMail`, `PubMedQA`, `arXiv`, `Wikipedia`, `PAWS-Wiki`, `WikiBio-GPT3`, and `RAID` are never redistributed verbatim; `experiments/phase2/w1_build_corpora.py` reconstructs all splits byte-for-byte from the immutable HF commit SHAs pinned in `experiments/phase2/config.py`.
2. **Storage Hygiene & Embedding Exclusion:** Raw float32 embedding tensors and model weights (`results/phase2/raw_embeddings/`, local `/content/` working directories) remain strictly git-ignored.
3. **Code vs. Research Artifact Licensing:** Repository source code is released under `Apache-2.0` (`LICENSE`); original synthetic fixtures (`experiments/fixtures/`), figures, and documentation follow permissive open-research licensing (`Apache-2.0` / `CC-BY-4.0`) with full upstream attribution for all 7 Hugging Face datasets and 16 open-weight models.
4. **Pure-NumPy Core Isolation:** Core mathematical primitives (`src/redraft_geometry_lab/`) and CI tests (`tests/`) have zero `torch`, `transformers`, `vllm`, or network imports. Offline Phase 2 configuration guard tests live in `experiments/tests/test_phase2_scripts_config.py` so GitHub Actions minimum-runtime verification stays strictly pure-NumPy.
5. **Pre-Public Privacy & Provenance Audit:** Before any public release, the working tree and release history are verified to contain zero credentials, tokens, personal email addresses, machine-local filesystem paths, or dead private-repository URLs.

---

## 7. Pre-Registration Deviations (Post-Execution Audit Log)

To maintain full scientific transparency between the pre-registered design above and the executed Phase 2 pipeline, all post-execution deviations are recorded here verbatim:

1. **Track H3 RAID Generator Scope (`llama-chat` Single-Generator Sample):** Deterministic streaming in `experiments/phase2/w1_build_corpora.py` selected `1,600/1,600` RAID AI documents (`800` raw + `800` paraphrased; `852` `id_train`, `216` `id_dev`, `532` `ood_test`) from `llama-chat` (the first generator appearing in the pinned RAID train parquet stream across each `source_id`). Consequently, Track H3c tests strict `source_id`-disjoint and held-out domain (`books`, `recipes`) transfer only; cross-generator OOD transfer was not tested and is scoped out of all H3c claims.
2. **Track H4 Policy `S3` Implementation and Multi-Candidate Pool Size:** The executed `S3` policy in `experiments/phase2/w7_h4_selection_ablation.py` broke ties among verifier-passing `A4` candidates using the unfitted `e5-large-v2` negative lag-1 cosine permutation Z-score (`-lag1_cosine_mean.z`, 50 draws, replacing `S2`'s `min(overlap_5gram)` tie-breaker) rather than a Dev-fitted multi-feature `B2` coherence classifier. In addition, only `8/78` `A4` attempts produced `>= 2` verifier-passing candidates (and `0/78` achieved blind joint qualification), so `S3` vs. `S2` tie-breaking had minimal headroom and zero blind-qualified yield.
3. **Track H3a Evaluation Split, Permutation Draw Counts, and H3b Probes:** H3a intact-vs-permuted evaluation ran on the `400` OOD-test documents (`books`, `recipes`), excluding `176` `id_dev` documents from the `576` re-encoded non-train pool; frozen within-document permutation nulls used `100` draws for the `1,200`-document segmentation subset and `50` draws for the remaining `1,800` RAID documents, the H2 panel (`W6`), and `S3` candidate selection (`W7`). `h3b_ridge_probes` in `h3_trajectory_geometry.json` remains empty `{}` because W5 blinded adjudication scored held-out Test revisions only (leaving zero Dev blind labels for train-only Ridge fitting); H3b prose-quality independence is therefore evaluated via the `160` length/genre/overlap-controlled family-cluster partial correlations (`n = 1,422` Test revisions).
4. **Track H1 `<= 15%` Token-Edit Bound Actuals:** Across `MUTATION-BENCH-v2` (`1,600` controlled mutated pairs), 6 of 8 controlled classes (`negation_flip`, `quantity_swap`, `unit_corruption`, `number_entity_binding_swap`, `certainty_inflation`, `causal_flip`) strictly satisfied `<= 4.76%` token edits (`0/1,200` above `15%`). By contrast, `26/200` `required_claim_omission` pairs exceeded `15%` (up to `30.52%`, bounded by the `0.35` omission cap in `w1_build_corpora.py`) and `79/200` `entity_role_reversal` pairs (mixing 100 synthetic + 100 PAWS-Wiki natural pairs) exceeded `15%` (up to `60.00%`).
5. **Track H2 Ledger Completeness Audit (`W3`), Verbatim 8-Gram Gate, and Witness-Free Verifier Gating:** Opposite-family completeness auditing of the `29` valid test families in the `30`-family Gold subset found `0/29` zero-omission ledgers (`22.14%` mean / `14.29%` median omission; `22.10%` across all `119` audited ledgers), and `w3_ledger_audit_receipt.json` recorded `verbatim_8gram_leakage.passes_lt_5pct_criterion = false` because `34/119` (`28.57%`) ledgers contained an isolated 8-gram match (max `20.28%`, mean `1.28%`). The gold-complete zero-omission stratum is reported explicitly as empty (`n = 0` families) rather than falling back to the `29` non-zero-omission Gold-30 families. Although both H1 witnesses (`Qwen3-14B` `+32.82 pp`, `Mistral-7B-Instruct-v0.3` `+10.69 pp`) passed the `+10 pp` certainty-recall kill gate (`retain_witness`), downstream H2 (`w4_6_grade_h2_verifier.py`) and H4 (`w7_h4_selection_ablation.py`) executed the calibrated witness-free primary verifier (`redraft_verify_v2_hard_min`) to hold a single uniform verifier architecture across all three generator families without adding generative witness inference or self-family overlap.
6. **Track H2/H4 Pure Blind Primary Endpoints:** Primary H2 and H4 `joint_qualified_yield` and critical error metrics are computed strictly from independent cross-family blinded rubric adjudication (`output_support == 1`, `required_source_coverage == 1.0`, `modality_preservation == 1`) without conditioning on `verifier_pass`, avoiding circular evaluation of verifier-gated policies (`S1b`, `S2`, `S3`). Verifier pass rates and auxiliary verifier-gated composites are reported separately.
