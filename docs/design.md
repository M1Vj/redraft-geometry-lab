# Representation and implementation design

## Input identity

Schema version 1.0 is defined by `records.py`; examples are executable fixtures. Each embedding row corresponds to one declared sentence/segment ID and exact text-span digest. Spans cover the entire declared text, including whitespace assigned to adjacent units. Offsets are Python Unicode code-point offsets, not UTF-8 byte offsets. The document SHA-256 is over exact UTF-8 source bytes. Hash declarations are **not authenticated**: without the source, the library can check shape, coverage declarations and consistency, but cannot prove extraction actually covered those bytes.

`coverage.expected_tokens` and `covered_tokens` are declared tokenizer accounting; they must match and truncation must be false. A real adapter must count before extraction and assert actual per-unit token coverage. A zero vector cannot stand for an omitted token or sentence. The core does not load models or repair missing coverage.

Provenance contains exactly encoder, revision, tokenizer_revision, layer, pooling, precision and segmentation_revision. Moving `main`, `master` or `latest` revision labels are rejected; arbitrary immutable-looking identifiers are still declarations, not verified artifacts. Synthetic fixtures are explicitly named synthetic. Metadata IDs can themselves be sensitive; use non-identifying IDs and keep real embeddings/prose out of the repository.

## Geometry

Every row is normalized to unit Euclidean length after scale-first normalization, avoiding overflow for finite large components. The policy deliberately removes positive per-row scale. It preserves orthogonal rotation invariance, but **not translation invariance**; cosine geometry changes when the origin changes.

Cosine distance is `1 - dot(unit_i, unit_j)`. Cloud statistics use all strict upper-triangle pairs. For centered unit rows with squared singular values `lambda`, entropy effective rank is `exp(-sum(p log p))`, `p=lambda/sum(lambda)`; stable rank is `sum(lambda)/max(lambda)`. These are covariance-spectrum summaries, bounded by the available sample rank, not estimates of a latent manifold's intrinsic dimension. Entirely degenerate clouds explicitly return zero rank.

Trajectory steps are differences of successive unit rows. Turning angle is arccos of normalized adjacent step dot products. Zero/near-zero steps (norm <=1e-12) have no defined turn; they are counted and excluded, with null summaries when no valid values exist. Lags 1,2,3 are reported separately; an unavailable lag is null, not zero. Reversal may preserve many summaries and some shuffles may be symmetric; these are incomplete descriptors, not full reconstructions.

Cross-space comparison requires identical document/family/hash, ordered IDs, per-unit hashes, spans, text length and segmentation revision. Dimensions can differ. Pearson correlation compares each encoder's aligned upper-triangle distance vector. Constant or insufficient distances produce null correlation. Small but varying computed distances are not discarded by their absolute scale. This describes the computed distances, not whether variation near numerical precision is meaningful. Mean absolute distance discrepancy is also reported, but neither result proves semantic equivalence or an invertible map. No coordinate alignment or reconstruction model is learned.

## Evaluation units

Family splitting hashes only the seed and source-family ID, independent of labels and row order. All revisions of a source must use the same family. Hashing does not discover semantic duplicates or ensure class/domain balance; empty/imbalanced partitions are deliberately exposed. Domain and generator holdouts require separate experimental manifests.

Bootstrap input is paired baseline/candidate measurements. The implementation first averages differences within each source family, then resamples families with replacement and reports a percentile interval for the equally weighted family mean. This is not a row-weighted estimand. At least two families are required, but two families are not sufficient for reliable scientific inference; report sample size and inspect stability. It does not fix adaptive selection, leakage, invalid labels or multiple comparisons.

## Prospective revision contract

A plan records source hash/length, provenance family/rights declaration, atomic claims with source spans, qualifications and protected literals, intended discourse order and precedence edges. The order must include all listed claims once and satisfy every edge. This does not prove claims were atomized correctly or that generated text follows the plan.

Arms carry model/prompt/sampler revisions and matched call/token ceilings. Budgets are declarations, not an execution ledger. No generation dispatcher, reservation system or paid API is present. The generated preservation prompt explicitly requires the complete source separately and refuses to reconstruct source prose from embeddings. Geometry is measurement-only in v1; detector-blind review must include output support, required-source coverage, readability and correction burden.

## Privacy and errors

The analysis output includes safe declared identifiers/provenance and aggregate metrics, never the vector matrix or source text. Unknown provenance keys are rejected. CLI file/parse errors do not echo source bodies or private filesystem paths. The prompt command intentionally outputs the submitted claim plan; use only cleared source content. Do not infer that embeddings are anonymous.
