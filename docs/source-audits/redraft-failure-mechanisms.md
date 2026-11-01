# Redraft: observed failure mechanisms and bounded interventions

Source audit, 2026-11-01. Reviewed Redraft main at `b8482eb4b7a037e206e1f443364ef94fa56cfcc2`. This is code/report inspection, **not an independently reproduced experiment**. Historical measurements below are reported results. No inference, provider scoring, dataset export or UI testing was performed for this audit.

## Bottom line

The reviewed evidence points primarily to model/objective mismatch and semantic drift, not a single remaining transport defect. More precision, retries or detector averaging are not established remedies. Test preservation-first generation and discourse planning under a fixed budget before adding elaborate detector-driven optimization. No result demonstrates guaranteed detector passage or a universal human-text manifold.

## Findings

### 1. Completed generation can still be ineffective

The GoHumanize comparison reports six EOS-complete generations with verified snapshot, tokenizer, rendered prompt and sampling: one exact copy, one equation-whitespace-only change and one omission of substantive conclusions. Five aligned diagnostic cases had word-sequence similarity 98.53–100% and source-overlapping unique output five-grams 95.88–100%; all five failed the local detector pair. Reported runtime was 13.35–18.68 seconds per case excluding setup. These tiny adaptive development samples are not population estimates or a fair model leaderboard.

[Comparison, lines 63–85](https://github.com/M1Vj/redraft/blob/b8482eb4b7a037e206e1f443364ef94fa56cfcc2/docs/evaluation/2026-11-01-humanizer-comparison.md#L63-L85)

The precision comparison reports twelve Humanizer-12B BF16/Q8 outputs, all EOS-complete. BF16 was not universally better. Both mathematical outputs were rejected; a 348-word BF16 output was outside the detector policy. One Q8 local-pair pass subsequently failed the target detector. The HIP probe reports three EOS outputs, none eligible for an unchanged-raw recursive stage because substantive corrections were needed. These reports do not justify treating every failure as truncation or expecting higher precision alone to solve quality.

[Precision report](https://github.com/M1Vj/redraft/blob/b8482eb4b7a037e206e1f443364ef94fa56cfcc2/docs/evaluation/2026-11-01-humanizer-precision.md) · [HIP probe](https://github.com/M1Vj/redraft/blob/b8482eb4b7a037e206e1f443364ef94fa56cfcc2/docs/evaluation/2026-11-01-hip-probe.md)

### 2. A testable prompt conflict

The generic rewrite instruction says to cut hedging while preserving every fact. Scientific modality and uncertainty are often part of a factual commitment. This is an **observed instruction conflict but an unproven causal explanation** of the reported failures. Published model-specific baseline wrappers should remain unchanged as controls.

Test a separate preservation-first arm retaining modality, comparisons, attribution, causal versus associative meaning, limitations and conclusions. A source-derived claim plan could supply context without becoming substitute prose. Hold model, revision, sampler, source families and call budget fixed.

[Prompt definitions, lines 4–47](https://github.com/M1Vj/redraft/blob/b8482eb4b7a037e206e1f443364ef94fa56cfcc2/packages/core/src/prompts.ts#L4-L47)

### 3. Repair budgets reveal generator weaknesses

Reported errors include percentage-points becoming percent, omitted standardization, changed association strength, narrowed scope, unsupported equivalence/simulation claims and omitted conclusions. The correction gate caps changed words at `min(12, max(1, floor(rawWords*0.1)))` and characters at `min(160, max(12, floor(raw.length*0.1)))`.

The useful intervention is better first-pass fidelity, not enlarging repair budgets until an assistant effectively rewrites the candidate. A general instruction model is a legitimate experimental comparator if it genuinely authors the output; a humanizer label is not proof of suitability.

[Editorial correction logic](https://github.com/M1Vj/redraft/blob/b8482eb4b7a037e206e1f443364ef94fa56cfcc2/packages/core/src/editorial.ts#L60-L82) · [Reported failure cases](https://github.com/M1Vj/redraft/blob/b8482eb4b7a037e206e1f443364ef94fa56cfcc2/docs/evaluation/2026-11-01-humanizer-comparison.md#L43-L51)

### 4. Routing is a policy requiring evaluation

The editorial workflow alternates Humanizer and Smaug according to attempt parity, beginning with Humanizer. Initial aligned comparison candidates did not achieve joint qualification. Those adaptive different-input observations neither rank the models nor establish that this routing policy is optimal. Compare complete policies at equal total generation budgets.

[Routing logic](https://github.com/M1Vj/redraft/blob/b8482eb4b7a037e206e1f443364ef94fa56cfcc2/packages/core/src/editorial.ts#L113-L123)

### 5. Local detector success is not target success or good prose

The MRI example passed the local pair (reported GPTTrace 0.0057306, MELD −2.2700) but the recorded GPTZero Model 4.1o observation was AI 100, Mixed 0, Human 0. A HIP von Neumann case showed the same local/target disagreement. A later aligned HIP local pass had target access unavailable: missing target evidence is not a reversal of prior failures.

The MRI candidate also contains telegraphic Methods/Results fragments. That is a separate readability concern, not an established explanation for the detector outcome. Its source is synthetic public evaluation material, not a verified scientific study. Select candidates with blinded quality/fidelity review before examining detector scores; report both outcomes separately.

[Qualified MRI example](https://github.com/M1Vj/redraft/blob/b8482eb4b7a037e206e1f443364ef94fa56cfcc2/docs/evaluation/2026-11-01-qualified-mri-example.json) · [Aligned HIP record](https://github.com/M1Vj/redraft/blob/b8482eb4b7a037e206e1f443364ef94fa56cfcc2/docs/evaluation/2026-11-01-aligned-hip.md)

### 6. Research workflow and product pipeline are different

Raw assembly preserves output and reports transport acceptance plus warnings; it does not establish editorial qualification. Generic verified scoring ranks tell-score, copying and length deviation, with additional rejection checks. Humanizer/Smaug profiles require raw plus the separate editorial workflow; the generic verified route throws for them. Model-specific prompt profiles return before generic tone/strength/voice controls. These are documented code paths, not newly reproduced bugs. Improving research qualification does not automatically improve the ordinary product experience.

[Pipeline, lines 111–213](https://github.com/M1Vj/redraft/blob/b8482eb4b7a037e206e1f443364ef94fa56cfcc2/packages/core/src/pipeline.ts#L111-L213) · [Prompt dispatch](https://github.com/M1Vj/redraft/blob/b8482eb4b7a037e206e1f443364ef94fa56cfcc2/packages/core/src/prompts.ts#L19-L47)

### 7. Length and domain policies matter

Default segmentation is 350 words; the reviewed provisional detector policy covers English abstracts of 100–312 words. The documented 348-word candidate was rejected. Plan coherent groups with expansion headroom; do not silently extend calibration scope, truncate output or split exhausted source families to obtain additional attempts.

[Segmentation](https://github.com/M1Vj/redraft/blob/b8482eb4b7a037e206e1f443364ef94fa56cfcc2/packages/core/src/segment.ts#L92-L93) · [Provisional policy](https://github.com/M1Vj/redraft/blob/b8482eb4b7a037e206e1f443364ef94fa56cfcc2/docs/evaluation/2026-11-01-detector-policy-provisional.json)

## Next bounded experiment

1. Fresh, rights-cleared, family-disjoint sources containing uncertainty, units, attribution, causality and conclusions.
2. Published prompt versus preservation-first/claim-context arm on one model, identical sampling and call budgets.
3. Preserve raw and corrected candidates separately; measure commitment retention, unsupported claims, natural prose, transformation outside protected terms, correction burden and actual setup/generation/scoring costs.
4. Blind quality review to detector scores and report all failed/excluded cases.
5. Score eligible exact outputs only with authorized detectors. Target unavailability means quality evidence only.
6. Reject an intervention that increases unsupported certainty, copying or broad repair needs, even if detector scores improve.

## Evidence limits

No independent experimental reproduction; no fresh visual QA. Attempts to open three pinned upstream model cards through the web tool failed, so upstream claims were not independently refreshed in this lane. Previously repaired `min_p` and Transformers API issues must not be presented as current defects. The audit does not cover every historical journal entry or every possible product path.
