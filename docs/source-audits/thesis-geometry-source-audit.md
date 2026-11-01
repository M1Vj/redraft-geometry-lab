# Existing text-geometry research: implementation and validity audit

2026-11-01 source inspection. Private project heads verified: THESIS `76ec37c66dbad0d14dd764c755a31e598e335c0b`; PARSEC `b82afd6a508abbdcd79e2c59663c2596c41a6f2c`; CANDID `42f1c2c0e44caefc2087e53f46942fc797a88d7b`. No experiments were independently reproduced. Historical metrics below are transcribed from repository artifacts, **not independently validated measurements**. No corpus text, model calls or repository changes were needed for this audit.

## Identification

Initial identification was provisional and too narrow. After the user's clarification that the remembered projects were created last month, PARSEC (created October 4) became the strongest timing-and-detector match; its experimental drivers include a frozen-embedding detector probe omitted from the README headline. CANDID (October 5) also has relevant embedding-to-phrase decoding and matching experiments, so describing it as unrelated was too broad. See [the corrected recent-project audit](recent-project-identification-addendum.md). THESIS remains a distinct, older geometry research source: Studies 1 and 2 compare RoBERTa hidden layers and content/function/whole-text partitions, and Study 2 adds GPT-2-medium likelihood/rank features. This audit's THESIS implementation findings remain valid; identification of the user's remembered project is not certain.

[Study 1 implementation](https://github.com/M1Vj/THESIS/blob/76ec37c66dbad0d14dd764c755a31e598e335c0b/implementation/README.md) · [Study 2 specification](https://github.com/M1Vj/THESIS/blob/76ec37c66dbad0d14dd764c755a31e598e335c0b/study-2/wiki/decisions/2026-07-04-phase5-methodology-spec.md)

## Implemented representations

**Study 1:** POS-based content/function partitioning; RoBERTa layers {3,6,9,12}; offset-aligned subword-to-word means; cosine point clouds capped at 256 points per partition; Vietoris–Rips H0/H1 persistence diagrams. Each partition produces 504 features (persistence, entropy, Betti curves, persistence image), combined to 1008. Persistence-image parameters are fit on training diagrams only. Classifier: scaled logistic regression plus held-out calibration. Baselines include mean embeddings, persistent-homology dimension and fine-tuned RoBERTa.

[Embedding code](https://github.com/M1Vj/THESIS/blob/76ec37c66dbad0d14dd764c755a31e598e335c0b/implementation/src/embeddings.py#L61-L130) · [Topology code](https://github.com/M1Vj/THESIS/blob/76ec37c66dbad0d14dd764c755a31e598e335c0b/implementation/src/topology.py#L49-L72)

**Study 2:** Channel A has nine features: TwoNN and Levina–Bickel MLE intrinsic dimensions for content/function/whole clouds, two content–function differences and one fallback indicator. Channel B has 28 features: content/function log-probability/log-rank distributions, each with five quantiles, variance and tail fraction. Training-only median shrinkage uses n/(n+40); the log-probability tail cutoff is fitted on human training tokens.

[Feature implementation](https://github.com/M1Vj/THESIS/blob/76ec37c66dbad0d14dd764c755a31e598e335c0b/study-2/implementation/src/s2features.py)

**Interpretive boundary:** point-cloud summaries are permutation-invariant after extraction. Contextual vectors contain contextual information, but these summaries do not explicitly model ordered sentence arrangement. They are not text reconstruction, a decoder or proof of a universal human-text manifold.

## Historical evidence and its limits

| Study 2 model | Clean AUROC | Paraphrase AUROC |
|---|---:|---:|
| Intrinsic dimension only | 0.670 | 0.541 |
| Geometry + LM-statistic fusion | 0.964 | 0.866 |
| Mean embedding + LR | 0.988 | 0.923 |

The stored leave-one-domain-out fusion score .915 exceeds Channel-B-only .860 and geometry-only .631; its stored paired fusion-minus-B interval is approximately .044–.065. This motivates testing complementarity, not assuming intrinsic dimension is the dominant signal. The pilot had already demoted ID as primary after all four layers failed its viability gate.

[Historical main table](https://github.com/M1Vj/THESIS/blob/76ec37c66dbad0d14dd764c755a31e598e335c0b/study-2/implementation/results_final/main_results.csv) · [Fusion ablations](https://github.com/M1Vj/THESIS/blob/76ec37c66dbad0d14dd764c755a31e598e335c0b/study-2/implementation/results_final/ablation_fusion.csv) · [Geometry ablations](https://github.com/M1Vj/THESIS/blob/76ec37c66dbad0d14dd764c755a31e598e335c0b/study-2/implementation/results_final/ablation_geometry.csv)

Important qualifications:

- Study 1's later surrogate AUROC≈1 bank was explicitly invalidated by length, detokenization artifacts, source/label confounding and cross-domain leakage. Do not use it as detector validation.
- Study 2 adaptive reliability weighting was not demonstrated. Multiplication before StandardScaler cancels a positive block weight. A post-standardization repair exists, but corrected remote execution and missing mandatory cells remain pending.
- Historical tables contain reused baseline rows with n_docs=0: not newly measured paired baselines.
- The reporting program is incomplete, including a missing fairness corpus and several required reliability/ablation cells.

[Validity record](https://github.com/M1Vj/THESIS/blob/76ec37c66dbad0d14dd764c755a31e598e335c0b/AGENTS.md) · [Weighting withdrawal and correction](https://github.com/M1Vj/THESIS/blob/76ec37c66dbad0d14dd764c755a31e598e335c0b/study-2/wiki/decisions/2026-07-22-completion-and-weighting-repair.md)

## Extractor pitfalls: do not transplant unchanged

In Study 2's extractor:

1. Punctuation is removed before both embedding and LM scoring (lines 55–68, 143–146, 187–199), changing the prose structure to be studied.
2. 380-word chunks are truncated to 512 subwords; unrepresented words retain zero vectors because zero counts become one (143–159). A word-count margin does not guarantee subword coverage. This code path is observed; corpus incidence was not measured here.
3. LM chunks similarly truncate 700 words to 1024 tokens without an explicit coverage assertion.
4. Models are loaded by names without immutable revision pins.
5. Resume ledgers identify only document IDs, rather than binding text digest, revision, tokenizer, layer, precision and extraction policy.

[Exact extractor](https://github.com/M1Vj/THESIS/blob/76ec37c66dbad0d14dd764c755a31e598e335c0b/study-2/implementation/remote/extract_features.py#L55-L210)

Study 1's original-text offset alignment and non-truncating subword windows are a better design starting point. Its non-overlapping windows still introduce boundary/context effects; evaluate sentence-aware or overlapping windows and retain coverage diagnostics.

## Reusable components

Reuse the design of training-only fit/apply boundaries, grouped source-family splits, paired cluster bootstrap, offset alignment, and geometry as an ablation channel. Keep historical negative findings visible. Independently test any port.

PARSEC provides Apache-2.0 NumPy temperature scaling and conformal prediction sets. Preserve license notices if copying. Its current bootstrap resamples rows: repeated revisions/paraphrases require cluster resampling. Conformal marginal coverage depends on exchangeability; it does not guarantee validity under generator/domain shift or automatically bound conditional selective risk.

[Calibration](https://github.com/M1Vj/parsec/blob/b82afd6a508abbdcd79e2c59663c2596c41a6f2c/src/parsec/calibration.py) · [Conformal](https://github.com/M1Vj/parsec/blob/b82afd6a508abbdcd79e2c59663c2596c41a6f2c/src/parsec/conformal.py) · [Bootstrap](https://github.com/M1Vj/parsec/blob/b82afd6a508abbdcd79e2c59663c2596c41a6f2c/src/parsec/bootstrap.py)

## New private prototype recommendation

Build an evidence-preserving revision research system, not a detector-score minimizer.

### Representations

- Preserve original token offsets, punctuation, sentence and paragraph boundaries.
- Per frozen encoder: content/function clouds plus simple dimension/covariance summaries.
- Ordered sentence trajectories: adjacent semantic distances, direction changes, lagged similarity and recurrence.
- A multi-scale graph separating sequential edges from semantic-neighbor edges.
- Compare relational structures across encoders; never directly subtract unrelated encoder coordinates.
- Bind source/candidate feature records to immutable hashes and extraction manifests.

### Revision

1. Extract factual commitments, numbers, scope, modality and attribution.
2. Generate bounded discourse-level revision plans.
3. Produce candidates under preservation constraints.
4. Reject drift, unsupported claims, truncation and gratuitous complexity.
5. Rank by blinded quality/coherence and preservation.
6. Measure geometric and held-out detector changes afterward.

Do not optimize distance to a supposed human manifold before proving that it predicts independently judged prose quality beyond length, topic, genre and encoder artifacts. A discriminative direction is not necessarily an editing direction.

### Falsifiable comparison

Compare baseline rewriting, claim-preserving rewriting, claim-preserving plus discourse planning, and only then validated geometry feedback. Match call budgets and use source-family-disjoint rights-cleared inputs. Primary outcomes: commitment preservation, unsupported claims, readability/coherence and editing burden. Secondary: geometry and held-out detector measurements. Sentence-shuffled controls test whether ordered features actually measure arrangement. Reject geometric feedback if detector improvement trades off fidelity/readability or vanishes against shallow controls.

## Data and licensing boundary

THESIS is private with no repository-wide license detected. Ownership does not establish redistribution rights for bundled papers/corpora. Prefer clean implementations of cited mathematical methods rather than wholesale copying. Do not transfer student/BAWE text, prompts, caches or embeddings into the new repository. Existing evidence records unresolved BAWE remote-processing clearance. Embeddings are sensitive derived data, not presumed anonymous. Start the new repository with code, synthetic fixtures, aggregate evidence and provenance schemas only.
