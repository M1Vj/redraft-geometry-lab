# Prior Prototype Notes: Frozen-Embedding Probes and Candidate Decoding

> **Scope Note:** This methodological memo summarizes design lessons drawn from earlier private research prototypes explored prior to this study. No private source trees, model weights, or raw corpora are required to reproduce any experiment in `redraft-geometry-lab`.

## Background

During early scoping for Phase 1–2, two adjacent lines of prior exploratory engineering were reviewed to separate reusable experimental controls from non-reusable components:

1. **Frozen-Embedding Detector Probe Prototype:** Evaluated a fine-tuned ModernBERT classifier alongside a frozen ModernBERT backbone (`last_hidden_state[:, 0, :]` document representation, logistic regression probe fit on clean examples, temperature scaling on held-out calibration splits, source-grouped splits across multiple domains and perturbations).
   - **Takeaway for Phase 2:** Keep frozen-versus-fine-tuned evaluation distinct, enforce strict source-family-grouped splits, pin every Hugging Face checkpoint to an immutable 40-character commit SHA, and make truncation length and pooling strategy explicit rather than implicit defaults (e.g., 512-token first-token truncation).
   - **Boundary:** Historical code alone is not empirical proof of execution; no prior prototype metrics are imported into this repository.

2. **Latent Option Construction and Phrase-Decoding Prototype:** Used a frozen backbone with learned cross-attention queries producing $K$ latent option vectors mapped via nearest-neighbor cosine retrieval (`RetrievalDecoder`) or linear phrase classification (`LearnedClassifierDecoder`), comparing exact-string, embedding-cosine, and IDF-overlap matching costs.
   - **Takeaway for Phase 2:** Embedding-to-phrase selection is not full-text inversion or reconstruction, and latent slot diversity does not guarantee factual preservation or readable prose. Compare representations through relational metrics (CKA, RDM correlation) rather than subtracting unrelated coordinate systems, and benchmark bounded candidate diversity against a matched greedy baseline.

## Practical Design Carryover

Reuse source-grouped splits, explicit revision pinning, sentence-order/trajectory controls, and relational cross-encoder comparisons. Keep factual preservation and independent blinded prose quality as primary endpoints; treat representation shifts as falsifiable hypotheses rather than evidence of a universal human manifold or improved writing.
