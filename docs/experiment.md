# First falsifiable revision experiment

This is a prospective protocol, **not a completed generation study**. The sample plan uses placeholders and invented claims. Resolve artifact IDs, supported runtime, source rights and a bounded compute allowance before any execution.

## Hypotheses

H1: preservation-first claim context reduces unsupported assertions and missing qualifications compared with the model's published prompt, at the same generation budget.

H2: explicit discourse planning improves independently judged coherence beyond claim context alone without losing required claims.

H3: ordered geometry carries information about arrangement beyond order-invariant cloud summaries and trivial length/topic features. Only if independently validated should a later arm test whether geometric feedback improves writing. Geometry is measurement-only in this release.

These hypotheses can fail independently. A detector improvement cannot compensate for factual loss or unreadable prose.

## Data and controls

Use fresh public-domain, licensed or invented development passages, with family-disjoint train/validation/test sets. Match topic, genre and length; retain source identity across paraphrases and revisions. Do not reuse charged or paused Redraft families, local Cosmos/SHADE sources, private thesis text, BAWE/student corpora or unlicensed bundled data. User ownership of a repository is not redistribution clearance.

Include uncertainty/negation, association versus causation, entity roles, exact quantities/units, comparison direction, attribution and required conclusions. Preserve full text and punctuation with tokenizer-offset coverage; reject truncation rather than padding missing words with zeros.

Controls: exact copy; sentence permutation; punctuation removal; omitted conclusion; negation/quantity/role flips; synonym-only edits; coherent manually reviewed rearrangement. Frozen-vector permutations establish diagnostic behavior only. Re-encode permutations separately to study contextual effects.

## Arms

A. Published model prompt.
B. Same model/settings with preservation-first claim context.
C. Same as B plus a declared discourse plan.
D. Future geometry-feedback arm only after geometry passes validation against independent quality labels and confound baselines.

One first-pass generation per family per arm; identical call and total generated-token ceilings, including reasoning and retries if applicable. Predeclare stopping rules. Preserve unknown outcomes and failure denominators. A complete EOS output is not acceptance. Do not silently repair, resample or retune thresholds until a favorable score appears.

## Primary evaluation

Review raw outputs blind to detector and geometry scores. Record source-claim coverage, output support, complete natural prose, coherence, transformation usefulness and correction burden. Retain per-claim decisions; an average can hide one critical false assertion. Compare raw versus selectively corrected outputs separately. Validate any learned semantic checker against adversarial controls before using it as a gate.

Report equal-family paired effects and uncertainty; additionally hold out domains and generators. Evaluate simple length/topic/mean-embedding baselines before complex topology. Never train a cross-encoder reconstruction on the very document whose reconstruction residual is evaluated. An embedding decoder/inversion model, if studied later, would require a separate privacy and generalization assessment.

## Secondary evaluation and stopping

Only eligible exact outputs receive authorized detector measurements; bind exact text hash, detector identity/version/time and genuine provenance. Current missing target access remains missing. Stop or reject an arm that wins only through omissions, reduced readability, copied prose, label/source leakage or overfitting a detector. No universal “human” representation direction is presumed.

## Success criterion

Advance only when a source-disjoint, independently reviewed comparison shows better writing with no material fidelity regression. Publish all failures and limits. This software release proves neither this success criterion nor a new humanizer's effectiveness.
