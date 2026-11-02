# Generalization across detector families: evaluation addendum

Date: 2026-11-02. Objective: test whether faithful, natural rewriting generalizes across detectors rather than fitting GPTZero. **No GPTZero API is required, sought or added.** The current compiler remains a CPU-only prompt experiment; no model generations or detector measurements have been performed by this experiment. No claim of success against all existing or future detectors is possible from a finite evaluation.

## Quality remains the primary endpoint

The source-visible/obscured × original/alternative-order ablation is unchanged. Select candidate methods on independent, score-blind assessment of factual support, source coverage, uncertainty preservation, coherence and naturalness. Do not select the best-scoring sentence, choose a rewriting arm per detector, tune phrasing against held-out scores, lower a detector threshold after seeing results, or retry until a favorable result appears. Keep refusals, incomplete generations, fidelity failures and unknown outcomes in the registered attempt ledger.

A favorable detector result is not proof of human authorship, factual truth or good writing. Record raw first-pass and selectively corrected outputs separately. Any final observation must identify the exact output bytes; editing invalidates earlier observations on those bytes. Preserve Redraft's existing family budgets and bounded correction rules.

## Freeze an evaluation matrix, not one commercial target

Before collecting scores, register available authorized detectors, their versions and declared operating points, and separate development from final evaluation. Group detectors by documented evidence where known—for example, likelihood/perturbation methods, supervised discriminators, and documented representation-based methods. Unknown proprietary implementations stay **unknown**, not assigned an invented architecture. Retrieval and watermark checks need their own documented assumptions: watermark evaluation requires known watermarked-generator provenance and appropriate verification prerequisites (including key access where required); absent prerequisites mean untested, not a pass. Provenance is separate evidence, not a substitute detector score. Shared training data and ancestry may make apparently different detectors highly correlated; vendor count is not independent family coverage.

Use leave-one-detector-family-out comparisons where there are enough genuinely distinct, documented families. Keep at least one final family entirely untouched during method selection. If only one family is available, label cross-family generalization **untested**. For a local detector with a threshold that requires calibration, use a separate, licensed genuine-human calibration partition at a preregistered false-positive operating point; never calibrate on the final evaluation partition. For proprietary labels without such control, report their declared outputs and limitations without treating scores as comparable probabilities.

The existing two invented fixtures are engineering smoke tests, not genuine-human controls or a detector benchmark. Authentic human reference material requires appropriate rights and reliable provenance. Machine-generated material requires recorded generator identity/settings when known; uncertain authorship belongs in a separate uncertainty category. No private draft, account token or corpus is transmitted by this compiler.

## Hold out the sources of variation together

- **Source family:** group original document, all derivatives, close paraphrases and near duplicates before splitting. Hash IDs alone cannot detect semantic overlap. Never put one revision in development and another in test.
- **Source generator:** reserve generator families/checkpoints not used to select the rewrite recipe; distinguish the source-generating model from the rewriting model.
- **Genre/domain:** predeclare materially different genres and report each separately. Do not infer coverage of clinical, legal or scientific writing from two fictional everyday examples.
- **Time/version:** freeze model, prompts, detector versions and evaluation date. Evaluate later versions/time windows as a separate prospective test. Once a held-out score is used for a design decision, that partition is development evidence; obtain a fresh test partition.
- **Length and language:** stratify or match document length and language, retaining the detector's minimum-length and coverage restrictions. Unsupported languages or partial scans remain explicitly unmeasured, not passes.

A realistic evaluation need not fill every combination immediately. Publish the matrix with populated, unsupported and missing cells; do not quietly relabel missing families or time windows as covered.

## Analysis and reporting

Preregister the comparison, exclusion rules, minimum evidence needed and primary quality endpoint before generation. Use the same model/sampler and output budget across ablation arms and report extra extraction/verification costs. Counterbalance generation/review order; blind reviewers to arm, model and scores. Independent source-grounded review must precede detector-result disclosure. Human review remains pending in this pilot; prior independent agent review is not a replacement.

Report fidelity failure, source coverage and blinded naturalness/coherence separately from detector classification. Report held-out genuine-human false-positive rates separately from calibration rates so a permissive detector is not mistaken for a better rewrite. For detector outcomes, show per-detector raw-output results and the **joint proportion of all registered attempts that are both fidelity-qualified and favorably classified**. Also show missingness, provider errors, unknowns and correction costs. A favorable conditional rate among only surviving candidates must not replace the all-attempt denominator. Unknowns are not measured successes; where relevant show bounds rather than silently treating them as observed failures.

Report per-group and worst-group rates for preregistered genre, source-generator, length and detector-family groups, with sample sizes and uncertainty. Report the pooled all-attempt joint yield and the equal-family-weighted joint yield separately: they are different estimands. Predeclare the primary weighting; equal-family weighting prevents prolific families from dominating but does not replace the pooled denominator report. Use family-clustered paired uncertainty estimates for arm differences; correlated variants and detector outputs must not be treated as independent samples. For many group comparisons, predeclare how multiplicity is handled or explicitly label intervals exploratory. Worst-group point estimates on tiny groups are unstable; report that limitation and do not advertise a robust minimum from sparse cells. Set sample size by the precision/power needed for the registered effect, not by an arbitrary success quota.

## Advancement and stopping conditions

An arm advances only if its quality/fidelity evidence supports it and a fresh held-out matrix supports the stated generalization scope. Reject an apparent detector improvement bought with omitted facts, changed modality, invented conclusions or unreadable prose. If effects disappear on a held-out detector family, genre, source generator or later version, report that negative result and narrow the claim rather than retuning on the same test.

No API integration is needed to implement this protocol. Use only already-authorized local/offline tools or exact-text owner-provided observations when available; absence of an external service does not block quality research. Existing access/spending/compute boundaries still apply. Results against a finite frozen detector set can support a bounded empirical statement—not “all detectors,” detector-proof writing or future-proof evasion.

## Relation to existing research

[Planning/realization separation](https://aclanthology.org/N19-1236/) and [AMR-based syntactic paraphrase control](https://aclanthology.org/2022.findings-emnlp.111/) motivate testing structure separately from wording, not a universal detector outcome. [DIPPER](https://proceedings.nips.cc/paper_files/paper/2023/hash/575c450013d0e99e4b0ecf82bd1afaa4-Abstract-Conference.html) reports historical paraphrase results and a retrieval defense, illustrating why success against one evaluated detector set cannot establish permanent generality. This addendum is a proposed experimental protocol, not a claim that these papers validated this implementation.
