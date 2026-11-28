# Source-obscured drafting: a falsifiable experiment, not a working humanizer

Date: 2026-11-02. Status: local CPU prompt compiler and invented fixtures only. **Zero model generations, zero target scans, zero evidence of a GPTZero-human outcome.** No production changes, runtime allocations or target-access attempts.

## Why this is different from another paraphrase prompt

The [current private quality pilot (PR 2)](https://github.com/M1Vj/redraft-geometry-lab/pull/2) has `ordinary` and `preservation` arms. Its preservation arm includes the original source and a ledger whose propositions repeat each source sentence verbatim. Removing only the `SOURCE` section would therefore leave effectively the whole source visible. This is not a bug in that pilot: its original question was whether explicit source-backed preservation helps. But it cannot isolate whether source surface form anchors a model to local paraphrase.

Here the writer receives a structured semantic representation rather than sentence-shaped source prose: subject, relation, object, polarity, modality, attribution, conditions. Source quotes and offsets remain in a separate verification view and never enter obscured writer context. A four-arm factorial crosses source exposure (visible/obscured) and proposed discourse order (original/alternative). All four use exactly the same fact records and instruction; independent semantic review is required before generation. Exposure only appends source prose; order only permutes complete fact records.

**Hypothesis, not established mechanism:** obscuring surface wording while retaining a complete semantic ledger may reduce sentence-level anchoring and improve structural variety without sacrificing meaning. Alternative order may or may not help coherence. A commercial paraphrase detector may still flag all outputs. The repeated owner failure establishes that the current recipe did not meet the reported target on that candidate; it does not establish that anchoring caused that failure. Raw candidate provenance and full provider fields are unavailable to this experiment.

## Prior art and limits on novelty

This is an experimental synthesis, **not a claim to invent semantic planning or paraphrase controls**.

- [Moryossef et al., NAACL 2019](https://aclanthology.org/N19-1236/) separate symbolic planning from neural realization and evaluate adequacy and fluency on WebNLG. This supports testing the separation, not transferring their results to academic prose or GPTZero.
- [Huang et al., Findings EMNLP 2022](https://aclanthology.org/2022.findings-emnlp.111/) use separate AMR and constituency representations for syntactic paraphrase control. A hand-authored seven-slot ledger is much less expressive than AMR and is not a reproduction of their trained model.
- [Krishna et al., NeurIPS 2023](https://proceedings.nips.cc/paper_files/paper/2023/hash/575c450013d0e99e4b0ecf82bd1afaa4-Abstract-Conference.html) demonstrate paragraph paraphrasing with lexical/reordering control and historical detector reductions, alongside a retrieval defense. Their result is not evidence of a current GPTZero pass or a universal evasion technique.

The new project-specific question is whether **withholding original surface prose**, after careful semantic extraction, improves the particular generator's writing over an otherwise matched source-visible control. It is distinct from merely specifying sentence-length variation, embedding optimization, synonym substitution or chasing local detector scores.

## What is executable

```
python -m unittest discover -s tests -v
python experiments/source_obscured_ablation.py experiments/fixtures/source_obscured_v1.json > /tmp/source-obscured-prompts.json
```

The fixture contains two wholly invented, nonmedical source families, five source-backed fact records each, and four paired prompts per family. The compiler validates hashes/spans, unique IDs, complete slot declarations, permutations and precedence. It omits claim IDs from writer payloads to avoid leaking original ordinal cues, constrains genre to controlled labels, and binds review declarations to source, ledger, orders and metadata. It emits exact prompt hashes, `generation_status=not-run` and `target_status=not-measured`. Every job also says `generation_ready=false` and `authorization=not-granted`, including declared-reviewed ledgers. These are prompt artifacts, not generation requests or permission grants. It has no model, network, detector or account client. It does not alter the existing pilot or reserve any calls.

A source/ledger eight-token-overlap diagnostic exposes obvious verbatim-ledger contamination. It is **not** a semantic, privacy, authorship or human-quality test; some legitimate technical expressions may match, and an adversarial reconstruction can evade it. The allow-list blocks accidentally serializing quote/span/review fields. Free-text slot values can still leak prose and require review.

The test `test_semantic_omission_is_not_machine_verified` deliberately changes a quantity and confirmation status in a structurally valid ledger. Validation still succeeds. This negative test makes the boundary explicit: hashes and schemas cannot prove semantic truth. Review declarations are not authenticated reviews. Independent agent fixture review is complete; current fixtures intentionally remain `pending` until human semantic review checks all information against source.

## Preregister before any generation

1. **Audit ledger fidelity first.** A reviewer who sees the complete source checks every ledger relation, role, unit, quantity, negation, modal, causal limit, attribution and condition, including information omitted from the ledger. Record disagreements, fix the ledger and freeze source+ledger+prompt hashes. A writer cannot recover what the extractor omitted. A second independently generated extraction is useful evidence, not proof; extractor cost must be reported separately. These fixtures are oracle-assisted and cannot establish an autonomous end-to-end system.
2. **Hold out source families and generator families.** Use development families for prompt/extractor changes. Freeze before testing on separately collected family-disjoint documents, including domains not used in tuning and outputs from generators not seen in development. Group near-duplicate sources and every revision under the same original family, not just string IDs. The two invented fixtures are smoke tests, never the held-out effectiveness set.
3. **Match the writer.** Pin model and code revisions, precision, chat template, tokenization and sampler. Use the same maximum output-token budget, temperature and registered seed schedule per source across four arms. One first-pass output per arm/seed; keep refusals, truncations and failures in the denominator. Record differing input-token costs: source-visible prompts are intentionally longer, so this experiment identifies exposure including its context-length effect, not a pure cognitive mechanism. A later length-matched neutral-context control can address that confound. Account for extraction and verification compute separately.
4. **Blind quality review before detector disclosure.** Randomize anonymized candidates. Reviewers see original source and candidate, but not arm/model, local scores, prior reviewers' reasons or target results. Assess naturalness, coherence, all-source-claim coverage, output support and preservation of uncertainty separately. Two independent reviewers followed by adjudication; report agreement and failures. Do not infer fidelity from cosine or a generator grading itself. Include deliberately altered role, number, negation, condition and causal-claim controls to test reviewers' sensitivity.
5. **Raw and corrected outcomes stay separate.** No agent rewrites the full paragraph. If source-grounded repairs are allowed under Redraft's existing selective-edit budget, preserve raw output, exact edits and final bytes. Re-review the corrected output independently. A correction invalidates any target observation on the previous bytes. Do not retain a low target score after changing the text.
6. **Target is a separate external observation.** Only if authorized access exists, record actual provider/version/time/coverage and exact final-text hash with the real report. Missing target evidence remains missing. No current target access is available here. Report both fidelity pass rate and jointly faithful/target-classified result over all registered outputs; never filter failures away to inflate success. No repeat-until-pass search. Detector classification is neither authorship truth nor quality.

## Advancement and stopping criteria

First answer whether structured extraction is sufficiently faithful. If ledger review reveals omissions that cannot be reliably corrected, stop the hidden-source arm rather than accepting silent loss. Then run a small quality pilot under separately authorized compute. Advance only if independent blind review does not show a fidelity or coherence regression and actual evidence supports the hypothesized change, with uncertainty reported. Select an arm on development evidence only; a fresh held-out test must remain untouched by score-based tuning.

Abandon or revise the hypothesis if hidden-source drafting merely changes words, produces templated slot narration, adds unsupported connective logic, loses conditions, or underperforms the matched visible-source control. A GPTZero-human classification obtained at the cost of factual drift is a failure, not a successful final result. A well-written faithful candidate with no target observation is useful writing evidence but **not** completion of the owner's requested target outcome.

## Current evidence

- 20 CPU-only unit/subprocess tests passed locally on 2026-11-02.
- Two invented fixtures compile to eight prompts; no model inference occurred.
- Independent agent implementation and fixture reviews: **completed**, with repairs documented below. Human semantic review, generated-output naturalness review, generation, source-family-held-out evaluation and live GPTZero evidence: **not completed**.
- Local source-obscured artifact has passed independent agent implementation/fixture audit and is ready for reviewable research publication, not generation, promotion or a production default change.

## Independent implementation critique

The first independent audit reproduced 16 passing tests but found unrestricted genre/ID metadata could leak source prose, review declarations did not bind ledger changes, malformed top-level input raised an unhandled exception, and overlap diagnostics used only original order. Repairs constrain genre, omit IDs from writer inputs, bind canonical ledger/order/source content, reject non-object fixtures, and measure the actual arm order. Four new regression tests cover these issues and nonauthorization despite declared review; 20 tests now pass. Semantic fixture review remains separate. No generator effect follows from these repairs.

Independent agent semantic review then found a real omission in the archive ledger: the source specified **handwritten** annotations, but the initial slot record did not. The slot now preserves that property. A second review of both exact invented sources found no further material omission, role reversal, strengthened modality or condition error across the ten fact records and their alternative orders. This is **independent agent review, not human-verified semantic fidelity**, and supplies no generated-output naturalness or detector evidence. Fixture review statuses intentionally remain pending. Final local rerun: 20 tests pass; eight prompts compile with zero generation-ready jobs. The independent implementation auditor separately reports ten adversarial tests passing after the repairs; those are attributed checks, not extra local tests.
