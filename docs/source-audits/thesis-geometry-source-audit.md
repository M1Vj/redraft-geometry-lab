# Prior Text-Geometry Prototype Notes: Implementation Pitfalls and Controls

> **Scope Note:** This methodological note summarizes implementation pitfalls and statistical lessons identified from earlier private text-geometry research prototypes prior to Phase 1–2. No private source trees, datasets, or unverified prior numbers are imported into `redraft-geometry-lab`; all empirical claims in this repository rest exclusively on the self-contained Phase 2 artifacts under `results/phase2/`.

## Key Methodological Lessons

### 1. Point-Cloud Summaries Are Permutation-Invariant

Static token point-cloud summaries (such as persistent homology, TwoNN, or Levina–Bickel MLE intrinsic dimension computed on contextual embeddings) are invariant to sentence reordering once extracted. Even though contextual encoders absorb local token context, cloud summaries do not explicitly model ordered discourse progression. Phase 2 therefore separates order-invariant cloud geometry (`B1`) from ordered sentence-trajectory geometry (`B2`) and validates `B2` against both frozen-vector permutations and full-document re-encoded contextual permutations.

### 2. Earlier Geometry Prototypes Exposed Severe Confound Risks

Review of earlier internal geometry experiments identified four recurring confounders that must be blocked by construction:

1. **Length, detokenization, and split leakage:** Pooled random splits across domains or source families allow simple length and lexical/domain shortcuts to inflate AUROC dramatically. Phase 2 enforces strict `source_id`-disjoint and held-out domain splits alongside an explicit pooled-random split diagnostic (`H3c`).
2. **Pre-standardization block weighting cancels out:** Multiplying a feature block by a positive scalar before `StandardScaler` has zero effect on the scaled features. Any feature weighting must occur after training-split standardization.
3. **Destructive preprocessing and silent truncation:** Stripping punctuation before embedding alters sentence boundaries, and truncating long chunks silently leaves zero-filled placeholder vectors unless coverage assertions are enforced. Phase 2 preserves original punctuation/offsets and uses long-context encoders (8k–32k tokens) for full-document re-encoded contextual permutations.
4. **Unpinned checkpoints and under-specified resume keys:** Loading models by mutable tag without 40-character commit SHAs breaks reproducibility. Phase 2 pins every model and dataset to immutable Hugging Face commit SHAs and verifies every output artifact via SHA-256 manifests.

## Reusable Design Principles Carried Into Phase 2

- **Training-only fit/apply boundaries:** Fit scalers, spherical corpus nulls, and linear probes strictly on training splits.
- **Cluster-grouped inference:** Use source-family-clustered paired bootstrap resampling rather than row-level resampling whenever multiple variants share a source family.
- **Relational cross-encoder comparison:** Compare independent encoder spaces via centered linear CKA and within-space RDM correlation rather than subtracting incompatible coordinate systems.
- **Null-control skepticism:** Treat intrinsic dimension and trajectory curvature as falsifiable ablations evaluated against matched spherical nulls and step-count-matched non-overlapping windows (`W=16, S=16`), not as evidence of a universal human manifold or an editing objective.

## Data and Licensing Boundary

No private student essays, restricted corpora (e.g., uncleared BAWE text), prior caches, or raw embeddings were transferred into `redraft-geometry-lab`. All Phase 2 corpora are reconstructed deterministically from pinned, permissively licensed public Hugging Face datasets (`PubMedQA`, `arXiv`, `CNN/DailyMail`, `Wikipedia`, `PAWS-Wiki`, `WikiBio-GPT3`, `RAID`), and committed artifacts contain only code, synthetic fixtures, aggregate metrics, scalar summaries, and SHA-256 provenance manifests.
