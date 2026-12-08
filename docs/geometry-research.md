# Human/AI text geometry: primary-source research and falsifiable prototype

Research date: 2026-11-01. Literature findings below are author-reported, not replicated here. No inference, training, dataset copying, or paid computation was performed. This is research guidance, not a detector-performance claim. Repository-specific findings are supplied by the separate source-inspection worker.

## Executive judgment

The user's idea is technically meaningful, but it needs a precise target: **measure how meaning develops through text across multiple representation systems, then test whether constrained structural editing improves writing without changing claims**. A universal human-text manifold, a fixed human intrinsic dimension, or a monotonic rule that more curvature equals better prose is not supported. Existing prior art already covers topology, trajectories, denoising reconstruction, regeneration distances, controlled syntax, and embedding inversion. The defensible contribution is an integrated, leakage-resistant experiment that separates these effects and tests quality rather than merely detector evasion.

Four objects must remain distinct:

1. **Point cloud:** token or sentence vectors considered as an unordered set; useful for spread, dimension estimates, and topology.
2. **Trajectory:** the same vectors in original order; useful for transitions, revisitation, progression, and repetition.
3. **Discourse/claim graph:** entities, propositions, supporting evidence, rhetorical dependencies, and argument structure.
4. **Cross-view correspondence:** aligned segments encoded by different layers or different encoders, compared through relational geometry or properly held-out reconstruction.

A low-dimensional visualization is an illustration, not evidence of separability in original space. Two layers from one encoder are multiple views but not independent encoders. Embeddings are model-dependent measurements, not direct observations of a human cognitive space.

## Primary-source evidence and prior art

### Intrinsic dimension and topology

[Tulchinskii et al., NeurIPS 2023](https://arxiv.org/abs/2306.04723) estimate persistent-homology dimension from contextual token embedding clouds. Their studied corpora exhibit lower estimated dimension for generated text; the paper reports language-dependent human averages and approximately 1.5 lower dimension for generated text. This is evidence about those encoders, corpora, generators, lengths, and estimators—not a universal physiological or authorship law. The [conference paper](https://papers.neurips.cc/paper_files/paper/2023/file/7baa48bc166aa2013d78cbdc15010530-Paper-Conference.pdf) is the relevant methodological source.

[Short-PHD, 2025](https://arxiv.org/html/2504.02873v1) addresses unstable short-text estimates by prepending off-topic content, with [official code](https://github.com/djwei96/ShortPHD). Its reported short-text gains emphasize how strongly estimation depends on sample size and protocol. An augmented input is no longer a property of the original document alone. Prefix sensitivity must be measured, not hidden; adding irrelevant material to an actual rewrite would be metric manipulation rather than better prose.

**Implications:** do not confuse covariance effective rank with intrinsic manifold dimension. A cloud statistic is invariant to permuting already computed vectors; contextual embeddings may themselves change if permuted text is re-encoded. Both controls are needed. Persistent homology is not automatically discourse analysis. Higher-dimensional topology is computationally and statistically harder than an MST/H0 summary and should follow, not precede, basic controls.

### Ordered embedding trajectories: very close prior art

[GTCL, July 2026](https://arxiv.org/html/2607.14967v1), with [official implementation](https://github.com/christopherburatti/GTCL-AIDetection), uses frozen Nomic embeddings of overlapping windows, a learned projection, consecutive differences, temporal contrastive similarities, and nearest-neighbor classification. Thus ordered latent trajectories are already an established research direction. Reported accuracy is high on reviews/news but lower on RAID. Crucially, the inspected protocol randomly splits each dataset 80/20 and pools training partitions: this does not demonstrate a wholly unseen domain or generator. Some geometric trends reverse on RAID. Its default overlapping windows also impose local similarity mechanically.

**Implications:** compare sentence segmentation, nonoverlapping windows, and overlapping windows at matched lengths. Never turn one observed direction into a global editing objective. The new lab should distinguish geometry-only descriptive analysis from supervised trajectory classification and from a writing-improvement intervention.

### Cross-view representations and domain shortcuts

[Restricted embeddings, EMNLP 2024](https://aclanthology.org/2024.findings-emnlp.992/) studies removing problematic subspaces/heads/coordinates to improve domain and generator transfer; [code](https://github.com/SilverSolver/RobustATD). Its results support treating topic/domain information as a possible shortcut, not assuming more embedding features always yield more reliable authorship evidence.

[Kornblith et al., ICML 2019](https://arxiv.org/abs/1905.00414) explains representation-comparison pitfalls when dimensionality exceeds sample count and develops centered kernel alignment. It motivates relational comparison across encoders instead of coordinate subtraction. Linear CKA is invariant to orthogonal transformations and isotropic rescaling, not arbitrary invertible transformations. CKA is a representation-similarity tool, not established evidence of human authorship.

**Implications:** cross-encoder agreement can capture topic or sentence length rather than writing origin. Reconstructing encoder B from A on the same tiny document risks trivial interpolation. Learn any mapping only on training families and evaluate held-out families, encoders, domains, and lengths. A low reconstruction error is not inherently human or AI.

### Three different meanings of reconstruction

[SCRN, 2024](https://arxiv.org/html/2406.01179v2) adds noise to encoded token representations, reconstructs them with a denoising autoencoder, and calibrates paired branches; [code](https://github.com/CarlanLark/Robust-AIGC-Detector). This is representation denoising, not text inversion or cross-encoder reconstruction. Robustness to random noise does not by itself establish adversarial robustness.

[Learn-to-Distance, ICLR 2026](https://arxiv.org/abs/2601.21895) learns a distance between text and an LLM rewrite. Its theoretical treatment assumes an LLM subspace and approximate projection-like rewriting; conditional mathematics should not be mistaken for empirical proof of a universal linear AI subspace. This approach requires rewrite/model computation, unlike an offline geometry diagnostic.

[DNA-GPT](https://arxiv.org/abs/2305.17359), [code](https://github.com/Xianjun-Yang/DNA-GPT), truncates text, regenerates continuations, and measures resemblance. It investigates reproducibility under a generator, not an intrinsic embedding inverse. Generator mismatch and query cost are material experimental factors.

[Vec2Text, EMNLP 2023](https://arxiv.org/abs/2310.06816), [code](https://github.com/jxmorris12/vec2text), iteratively reconstructs text from embeddings and reports strong exact recovery for short inputs in its studied encoders. An embedding can therefore leak source text; it is not automatically anonymous. Inversion optimizes recovery of an input, not good restructuring. It does not supply a universal inverse for arbitrary encoder spaces.

### Discourse, syntax, and controlled creation

[IDEATE, LREC-COLING 2024](https://aclanthology.org/2024.lrec-main.751/) combines internal mention graphs and external knowledge-graph entities for detection. This is relevant prior art for text structure beyond lexical style. Knowledge coverage and factuality are not authorship ground truth; claim graphs are more valuable here as constraints on an editor.

[Formal syntactic comparison, ACL 2025](https://aclanthology.org/2025.acl-long.443/) studies grammar-type distributions in human and six-LLM news text. [AI Argues Differently, EMNLP 2025](https://aclanthology.org/2025.emnlp-main.1755/) studies linguistic and argument-quality features. Both motivate structured analyses while remaining genre/task-conditioned. [Linguistic and embedding profiling, 2025](https://arxiv.org/abs/2507.13614) reports syntax and semantic-diversity differences that vary with domain/model/decoding, cautioning against simple universal complexity rules.

[SCPN, NAACL 2018](https://aclanthology.org/N18-1170/) generates paraphrases conditioned on target syntax. [Neural Syntactic Preordering, ACL 2020](https://aclanthology.org/2020.acl-main.22/) proposes structural rearrangements and uses them to guide generation, rather than merely substituting synonyms. [AMR-enhanced controlled paraphrasing, 2022](https://aclanthology.org/2022.findings-emnlp.111.pdf) separates semantic graph and syntactic representations. These are stronger conceptual starting points for a structural editor than adding random lexical variation.

[DIPPER](https://arxiv.org/abs/2303.13408) is a paragraph paraphraser with surrounding-context conditioning, lexical diversity, and content-reordering controls. Its detector results are historical robustness evidence, not proof of modern quality or factual preservation. Its 11B model is not a sensible first CPU-only baseline. Detector-guided optimization already exists, e.g. [AuthorMist](https://arxiv.org/abs/2503.08716); the proposed lab should not relabel such reward optimization as discovering human writing.

### Evaluation that can disprove the hypothesis

[RAID](https://arxiv.org/abs/2405.07940) covers many generators, domains, attacks, and decoding strategies and demonstrates sensitivity to distribution shifts. [MAGE](https://arxiv.org/abs/2305.13242) is another multi-domain/multi-generator reference. [PADBen](https://arxiv.org/abs/2511.00416) explicitly distinguishes paraphrases of human-authored and generated text, including iterative rewrites. These distinctions matter: editing human text with a model is not the same provenance condition as generating from scratch.

[MAUVE](https://arxiv.org/abs/2102.01454) compares generated and human text distributions using divergence frontiers in quantized embedding space. It is a corpus-level measure, not a per-document factuality check or authorship certificate. Between-document diversity must not be confused with within-document coherence, and a score improved by topic drift is not a writing improvement.

## Proposed experiment: multi-view structure, fidelity first

This is an original experiment proposal, not a claim of demonstrated novelty or efficacy.

### Phase A: honest offline measurement kernel

Accept precomputed aligned sentence/window embeddings plus immutable provenance: document ID, source-family ID, author/generator, domain/language, encoder identifier and revision, layer/pooling/tokenization, segment spans, truncation and normalization policy. Preserve punctuation in source and do not silently pad missing/truncated segments with zero vectors. Reject nonfinite vectors and invalid alignment. Mark unsupported/degenerate statistics unavailable, not zero.

For sequence X=(x_1,...,x_n), compute:

- **Ordered steps:** d_i=x_(i+1)-x_i; step norms, dispersion, and turns from normalized adjacent steps. Zero-length steps need explicit handling and reported counts.
- **Progression:** endpoint displacement divided by path length; near one can mean linear progression, not better authorship. Zero path is undefined.
- **Recurrence:** lag-k distance/similarity profiles and repeated-segment rates. Loops may be useful explanation or redundant repetition; context matters.
- **Cloud baselines:** centered covariance spectrum; participation ratio (sum eigenvalues)^2/sum eigenvalue squares. Label as effective rank, bounded by n-1, not true intrinsic dimension.
- **Cross-view geometry:** relational distance correlation and centered linear CKA on exactly aligned segments. CKA = ||Xc^T Yc||_F^2 / (||Xc^T Xc||_F ||Yc^T Yc||_F). Denominator zero means unavailable. Coordinates from different encoders must not be subtracted.
- **Optional later:** MST scaling/PHD with explicit sample-size checks, stable subsampling, and uncertainty; graph spectral measures with recorded graph construction and threshold sensitivity.

### Phase B: falsifiable measurement study

Use licensed/public or owner-authorized text; no proprietary text or embeddings uploaded to third parties. Build matched source families containing human originals, raw generations, human revisions, model paraphrases of human originals, and model paraphrases of generations. All descendants, near duplicates, prompts, and source references from a family must stay in one split. Group by author/topic/source where appropriate; generation/date/domain holdouts are additional tests, not substitutes for source-family grouping.

First ask whether geometry predicts blinded quality after controlling length, domain, encoder, content, and generator. Compare against cheap length/punctuation/lexical baselines and pooled cloud features. Use simple regularized models before high-capacity classifiers. If gains vanish in family-held-out or encoder-held-out tests, report the negative result. Never fit feature scaling, projections, whitening, calibration, selection, or thresholds on test data. Dataset balancing and prevalence affect interpretation; report AUROC alongside false-positive operating points and subgroup uncertainty, not accuracy alone.

### Phase C: structural editor with measurable constraints

Pipeline: extract a source claim ledger → propose alternative rhetorical plans → rewrite at paragraph granularity → validate factual/semantic constraints → conduct blinded quality comparison → record geometry as a diagnostic.

The claim ledger should cover names, quantities/units, dates, negation, causal direction, uncertainty, attribution, citations, and argument roles. A rewrite can reorder exposition without inventing facts, converting correlation to causation, dropping caveats, or reversing roles. Bidirectional entailment can help flag problems but is fallible; targeted mutation tests and human claim checks remain necessary. High embedding similarity alone misses negation and role swaps.

Compare equal-budget conditions: identity, ordinary rewrite, explicit structural-plan rewrite, and structural-plan plus geometry-informed selection. Hold the editor and number of candidates constant. Geometry is allowed to influence selection only after quality correlation is established on development data; never make maximal curvature/diversity the objective. Unchanged input can be the correct fallback. Preserve authorship/provenance rather than presenting detector scores as proof of human creation.

## Required ablations and numerical invariants

1. Frozen-vector permutation: cloud statistics and joint-view CKA unchanged; ordered metrics may change. A straight-line/permutation fixture should establish expected sensitivity, not assume every permutation changes every statistic.
2. Re-encode reordered text separately to test contextual encoder effects.
3. Orthogonal rotation invariance; translation invariance only for difference/centered metrics; isotropic-scale policies explicit. Raw distances scale, normalized ratios do not.
4. Sentence vs nonoverlap vs overlapping-window segmentation; matched length and truncation budget.
5. One encoder, multiple layers of one encoder, and genuinely different encoder families as separate ablations.
6. Degenerate repeated vectors, tiny n, zero steps, zero centered variance, NaN/Inf, duplicate IDs, missing segments, inconsistent dimensions, and numeric extremes.
7. Lexical-only, cloud-only, trajectory-only, and combined baselines; randomized labels and within-family label leakage checks.
8. Different domains, languages, human proficiency levels, generators, decoding settings, paraphrase depth, and document lengths.
9. Cross-view reconstruction, if added: train-only cross-fitted mapping, both A→B and B→A, parameter-count control, and independent encoder holdout.
10. Cluster bootstrap by source family, not individual sentences or rewrite candidates; paired comparisons and all-failure denominators.

## Feasibility and stopping rules

The numerical kernel runs on CPU with cached embeddings and no model access; its synthetic tests validate mathematics and data contracts only. Real embedding experiments can start with two pinned small local encoders from genuinely different families once model downloads and dataset licenses are checked. Keep batching/maximum length explicit; do not claim performance without measuring throughput and memory on the actual environment. Higher-order topology, language-model regeneration, and training a controlled editor are later stages.

Success means a repeatable improvement in blinded naturalness, clarity, audience fit, and fidelity over an equal-budget ordinary rewrite, while preserving claims and reporting rejection/copy rates. Report joint qualified yield, cost, latency, and failure cases. Lower detector scores alone are not success. If structural/geometry guidance adds no held-out quality benefit, retain it as a research diagnostic and do not integrate it into Redraft production defaults.

No paper in this pass establishes a universal, invertible human manifold or validates this proposed combined method. That uncertainty is exactly what the private research lab should test.
