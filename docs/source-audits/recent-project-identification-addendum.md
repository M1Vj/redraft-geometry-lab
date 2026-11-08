# Correction: October projects and the remembered embedding detector

2026-11-01, after deeper source inspection prompted by the user's timing clarification. This supersedes the initial assumption that THESIS was necessarily the remembered project. No model execution, data export or remote mutation was performed. Historical outcome reports were not independently reproduced.

## Search coverage

Authenticated owner search returned 68 repository names on page 1 and none on page 2. Names were filtered against the 31 exclusions before content access. October-creation search returned four repositories and an empty second page: PARSEC, CANDID, Redraft and TRIAD. TRIAD's inspected tree is the product-studio website, not a detector. September search added five names but no similarly named detector candidate. Search inventories are visibility-bounded, not proof that no inaccessible or deleted project exists.

Inspected full current trees of PARSEC and CANDID, all Python experiment files by source/keyword pass, relevant model/backbone/query/loss/decoder implementations, portfolio documents, PARSEC model card/results/summary and all listed non-main branch comparisons. PARSEC had 13 branches including main; CANDID had 5. Ahead branches change calibration, ranking, compatibility or conformal code/tests; no separate experimental encoder branch was found. This is not an exhaustive audit of deleted branches or every historical commit.

## PARSEC: strongest timing-and-detector match, with an actual embedding probe

Created **2026-10-04T11:26:43Z**, current head `b82afd6a508abbdcd79e2c59663c2596c41a6f2c`.

The README's reported comparison is fine-tuned ModernBERT versus zero-shot kev-0.8b. Deeper experimental source adds a third arm:

- **Rung 1:** `answerdotai/ModernBERT-base` with a fresh two-class head, fine-tuned on clean (`none`) examples.
- **Rung 2:** the same ModernBERT backbone frozen; `last_hidden_state[:,0,:]` is the document representation. A logistic regression probe is fit on clean examples, temperature fitted on calibration examples, and evaluation embeddings computed separately for each attack. Three seeds are configured.
- **Rung 0:** kev-0.8b zero-shot classification with three prompt wordings. Its documented base is Qwen3.5-0.8B; this is another model family, but not a direct coordinate-level embedding comparison.

[J10 driver introduction](https://github.com/M1Vj/parsec/blob/b82afd6a508abbdcd79e2c59663c2596c41a6f2c/experiments/j10_driver.py#L1-L28) · [Frozen-embedding probe, lines 501–588](https://github.com/M1Vj/parsec/blob/b82afd6a508abbdcd79e2c59663c2596c41a6f2c/experiments/j10_driver.py#L501-L588) · [J10b probe](https://github.com/M1Vj/parsec/blob/b82afd6a508abbdcd79e2c59663c2596c41a6f2c/experiments/j10b_driver.py#L561-L648) · [Dedicated rung-2 launcher](https://github.com/M1Vj/parsec/blob/b82afd6a508abbdcd79e2c59663c2596c41a6f2c/experiments/j10t_r2.py)

J10's code specifies twelve attack cells across eight domains, a clean-trained detector, and source-grouped splits. That is a more relevant reusable experimental scaffold than the README alone suggested. However **code is not proof of execution**: the checked-in current prediction inventory and `results/summary.json` contain rung0/rung1 cells, not rung2. I did not locate a banked rung2 result in the inspected current tree. Do not report the frozen probe as measured success or reuse the headline metrics for it.

[Recorded results](https://github.com/M1Vj/parsec/blob/b82afd6a508abbdcd79e2c59663c2596c41a6f2c/docs/RESULTS.md) · [Summary bank](https://github.com/M1Vj/parsec/blob/b82afd6a508abbdcd79e2c59663c2596c41a6f2c/results/summary.json) · [Model card](https://github.com/M1Vj/parsec/blob/b82afd6a508abbdcd79e2c59663c2596c41a6f2c/docs/cards/model-card.md)

Representation caveats: frozen probe truncates at configurable maximum length (default 512), selects first-token rather than mean/sentence pooling, and loads model names without immutable revisions. These choices must be explicit ablations in a new multi-encoder study. No inverse reconstruction model or cross-encoder geometry alignment was found in these inspected experiments.

## CANDID: relevant latent option construction and phrase decoding

Created **2026-10-05T00:30:03Z**, current head `42f1c2c0e44caefc2087e53f46942fc797a88d7b`.

- A frozen ModernBERT backbone supplies pooled input and token memory in trained experiments; a tiny embedding-bag backbone is used for library/test and closed-set experiments.
- Learned queries cross-attend to token memory, producing K option vectors.
- `RetrievalDecoder` maps each vector to the nearest normalized phrase embedding by cosine similarity. `LearnedClassifierDecoder` maps D-dimensional vectors to phrase-table indices with a learned linear classifier.
- P01 compares a trained one-pass option generator, nearest-neighbor phrase proposal plus cosine scoring, and gold-given option scoring.
- P02 compares **exact-string, embedding-cosine and IDF-overlap matching costs**, not several independent embedding encoders.

[Queries](https://github.com/M1Vj/candid/blob/42f1c2c0e44caefc2087e53f46942fc797a88d7b/src/candid/queries.py) · [Decoder implementations](https://github.com/M1Vj/candid/blob/42f1c2c0e44caefc2087e53f46942fc797a88d7b/src/candid/decoding.py) · [P01 experimental comparison](https://github.com/M1Vj/candid/blob/42f1c2c0e44caefc2087e53f46942fc797a88d7b/experiments/p01/p01_job.py#L1-L45) · [P02 cost comparison](https://github.com/M1Vj/candid/blob/42f1c2c0e44caefc2087e53f46942fc797a88d7b/experiments/p02/run.py#L1-L30)

This is **embedding-to-phrase selection**, not full-text inversion/reconstruction. The query-module documentation explicitly says a reconstruction decoder for text decisions is absent. It could inspire candidate-plan generation and diversity control, but is not an existing humanizer. Historical README results report slot diversity improvements without reliable answer recall/accuracy; do not equate diverse candidate representations with useful language.

## Revised confidence and practical use

1. **PARSEC:** high confidence it is an October AI-text detector project; moderate confidence it is the user's remembered project. It contains a real frozen-representation probe beyond calibration utilities.
2. **CANDID:** high confidence it is an October embedding-based candidate/phrase-decoding project; plausible source of the memory of comparing representations. Not an AI-authorship detector in inspected code.
3. **THESIS:** high confidence it contains explicit text geometry/topology; older creation date (March 31) makes it a less certain match to the clarified recollection.

Recommended new work: reuse PARSEC's frozen-versus-fine-tuned experimental distinction, extend to explicitly pinned multiple encoders with independently fitted probes, add sentence-order/trajectory controls, and test CANDID-inspired bounded plan diversity only against a simple generation baseline. Compare representations through relational metrics rather than subtracting unrelated coordinate systems. Keep factual preservation and blinded prose quality primary; representation shifts are hypotheses, not a universal human manifold or evidence that a detector-guided edit is good writing.
