# Redraft: stronger methods, realistic candidates, and a falsifiable next experiment

Research checked 2026-11-01, approximately 22:26–22:31 UTC. Research-only lane: no model inference, GPU jobs, paid calls, private-draft uploads, or production changes. Public artifact metadata was fetched; visible files are not evidence of successful loading or execution. This report complements the existing November 1–2 research inventory, the copy/repetition diagnostic work, and the separately owned Cosmos investigation; it does not claim those lanes.

## Bottom line

No newly examined release justifies saying that Redraft now works against the current target detector. The most defensible improvement is **changing the rewriting architecture and acceptance criteria**, then testing that change with an already pinned model. A system can copy faithfully, rewrite fluently while losing qualifications, or reduce a proxy detector score; none is equivalent to a useful, faithful rewrite.

Priority order:

1. Calibrate a small independent source-support verifier against actual retained failure cases and adversarial controls.
2. Compare the same existing generator with and without source-backed claim preservation and paragraph-local editing, at equal total generation budget.
3. Use explicit diversity controls as an ablation, rather than repeatedly regenerating the document until a score improves.
4. Treat newly found Paraphase-4B as an email-only experimental comparator; do not replace the academic/technical pipeline with it.
5. Do not prioritize bigger HIP, another generic detector-reward finetune, or an expensive orchestration stack without new causal evidence.

These are testable engineering hypotheses, not measured Redraft improvements.

## 1. What the observed failure pattern implies

The parent’s independent audit at Redraft main `b8482e` additionally identifies a concrete prompt conflict: the Humanizer-12B instruction to cut hedging can destroy required uncertainty. It reports hardcoded Humanizer→Smaug routing, completed-EOS outputs with copying/claim drift, and a documented 100–312-word domain versus 350-word chunking. These findings are supplied by the parallel audit, not independently re-tested in this research lane. The first causal experiment should therefore vary the preservation-first prompt at a fixed head before changing production routing or claiming that larger models solve the failure.


The retained project evidence includes high-copy candidates that preserve content but fail detection, and more altered candidates that lose conclusions or other source information. This is a constrained optimization problem: maximize useful style improvement **subject to complete required-content preservation**, not a weighted average where a detector-score gain can compensate for a changed claim.

Separate at least four outcomes:

- **Fidelity:** every required source assertion remains; output assertions are source-supported.
- **Rewrite usefulness:** the prose improves for the requested audience, rather than merely changing tokens.
- **Transformation:** copying, length, repetition, and changed-span measurements describe what happened.
- **Detection:** measured against the actual named/versioned endpoint, only where access and a valid fresh evaluation exist.

The current copy/repetition diagnostic is a useful measurement layer, not a semantic judge. Nor should high copy automatically fail a paragraph containing citations, equations, quotations, or precise technical terminology. Protecting those spans is legitimate; the editing opportunity lies elsewhere.

## 2. The strongest actionable method: bidirectional, source-backed fidelity

[FActScore](https://aclanthology.org/2023.emnlp-main.741/) checks atomic factual support. Its precision framing motivates an important distinction: a rewrite can contain only supported statements yet omit necessary source content. Therefore, Redraft needs both output-support precision and required-source coverage. Applying this distinction to rewriting is our engineering synthesis, not a demonstrated detector result.

A practical source ledger should retain source spans, entity identities, predicate arguments, numbers/units/dates, negation, quantifiers, modality, attribution, and whether each claim is required. A rewritten assertion should point back to its supporting source span; each required source assertion should point forward to the output that preserves it. The source is the authority—including attributed opinions and uncertainty—not an external knowledge base that silently “corrects” the author.

Atomization is not infallible. [D-FActScore](https://aclanthology.org/2024.findings-acl.160/) exposes errors from combining individually supported facts with ambiguous entities. [DnDScore](https://aclanthology.org/2025.emnlp-main.1205/) shows that decomposition and decontextualization choices affect verification. Keep original spans and identities attached, and inspect paragraph-level relationships after claim checks.

### Released verifier candidates

| Candidate | Available artifact / license | Appropriate next use | Limits |
|---|---|---|---|
| MiniCheck-Flan-T5-Large | Public 770M model; approximately 3.13 GB weights; MIT model card, Apache-2.0 code | Calibrate sentence/claim support on public retained pairs and corruption controls | Does not itself measure missing source content; advertised benchmark results are not Redraft validation |
| AlignScore-base / large | Public 125M / 355M checkpoints; MIT card | Independent support diagnostic and experimentally calibrated reverse coverage | Best-match chunk aggregation and means can hide individual critical failures |
| MeaningBERT | 110M architecture; MIT research code | Optional meaning-preservation comparison | Simplification-focused; downloadable checkpoint not independently established here |

[MiniCheck paper](https://aclanthology.org/2024.emnlp-main.499/), [model/files](https://huggingface.co/lytang/MiniCheck-Flan-T5-Large/tree/main), [official code](https://github.com/Liyan06/MiniCheck). The authors report GPT-4-level benchmark accuracy at much lower cost, not a universal guarantee. Their sentence-level claim guidance fits the proposed diagnostic. Do not confuse these weights with [Bespoke-MiniCheck-7B](https://huggingface.co/bespokelabs/Bespoke-MiniCheck-7B), whose card is CC-BY-NC-4.0.

[AlignScore official implementation](https://github.com/yuh-zha/AlignScore), [model files](https://huggingface.co/yzha/AlignScore/tree/main). Reverse-direction coverage is a proposed application requiring calibration, not an established equivalence test. Store individual claim decisions and critical-failure reasons rather than just an average.

[MeaningBERT research](https://pmc.ncbi.nlm.nih.gov/articles/PMC10557945/), [code](https://github.com/GRAAL-Research/MeaningBERT). Its relevance is meaning preservation, not current detector performance.

No verifier should become an automatic production gate before category-specific false acceptance is measured. A second model can confidently share the first model’s mistakes.

## 3. Editing architecture rather than repeated global paraphrasing

[FELIX](https://aclanthology.org/2020.findings-emnlp.111/) decomposes editing into selection/reordering and insertion; its favorable task results support bounded-editing research, not a long-document guarantee. [Official code](https://github.com/google-research/google-research/tree/master/felix) is available under Apache-2.0; a ready-to-use checkpoint for this task was not verified.

The immediate Redraft experiment does not require implementing FELIX or training a model. Use the existing generator:

1. Build a source-backed ledger and mark protected literal spans.
2. Partition by paragraph or argument unit, retaining neighboring context and document purpose.
3. Select a concrete edit objective: reduce repetition, clarify syntax, improve transitions, or adjust formality.
4. Generate one candidate with a fixed total token budget.
5. Compare the output with required claims, entities, quantities, qualifications, and attribution.
6. Permit a bounded local repair only in a separately budget-accounted arm.
7. If the repair fails, show the unchanged span and failure reason rather than silently branding it a successful rewrite.

This preserves discourse better than disconnected sentence rewriting and reduces the area exposed to repair-induced drift. A claim map emitted by the generator is evidence to inspect, not self-certification. Independent checks still read the actual source and output.

[CoEdIT](https://huggingface.co/grammarly/coedit-large) offers editing-specific 770M/3B/11B research baselines, but weights are CC-BY-NC-4.0. Its [repository](https://github.com/vipulraheja/coedit) notes a 69K released dataset versus 82K used in the paper because of licensing exclusions. It is not the default commercial deployment recommendation or an exact reproduction package.

## 4. Newly investigated generation candidates

### General instruction-following control: Qwen3.5-9B

[Official Qwen3.5-9B card](https://huggingface.co/Qwen/Qwen3.5-9B) supplies a public Apache-2.0 post-trained model, verified revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, not a detector-specialist derivative. Its author-reported IFEval score is 91.5 versus 89.8 for Qwen3.5-4B; this supports a general instruction-following comparator, **not proven superiority on faithful rewriting**. Use text-only inputs, a pinned compatible runtime/chat template, and explicit thinking configuration; include all generated reasoning tokens in cost accounting. Public metadata lists 9,653,100,528 BF16 parameters plus a small F32 component, implying approximately 19.31 GB of parameter storage before runtime overhead, so a standard 16 GB Colab GPU fit is not established. A quantized artifact needs a separately pinned revision and equivalence checks; do not silently substitute it. Compare it with the task-matched 12B humanizer using the same preservation-first objective and total budget. A win would test whether general instruction compliance matters more than humanizer-specific training.


### Paraphase-4B: real recent artifact, wrong default domain

[Official card](https://huggingface.co/chadstthomas/Paraphase-4B), revision `c872a4659418c54f7c6fdcecd9830dedd4fc925f`, updated October 24. Apache-2.0 Qwen3.5-4B derivative, Q8 approximately 4.48 GB; Q4 is experimental and below its release gates. English email only—not documents, chat, or non-English. It uses an input/output-based retry policy; that extra generation must count against comparison budgets. The card reports only a small Pangram evaluation, no human prose-quality evaluation, and continued copying risk. Its selected 13-item follow-up improved 10 cases, missing its declared improvement gate of 11. No current GPTZero evidence. Treat the card’s memory guidance as author guidance, not a verified Colab fit. Use only if email becomes an explicit evaluation stratum; not a replacement for technical paragraphs. Training includes AESLC-derived text; license metadata alone does not establish all training provenance.

### HIP 8B/14B/70B: released does not mean stronger enough

[HIP paper](https://arxiv.org/html/2605.19516v1) directly studies size and iteration. Beyond 4B it reports modest, nonuniform frontier changes; larger models do not reliably dominate. More iterations trade semantic similarity for greater detector-assigned human probability. Thus “try 14B” is a low-priority hypothesis unless the equal-budget fidelity frontier improves. These are author results on specified detectors, not independent current GPTZero replication.

[Official repository](https://github.com/YixuanEvenXu/humanization-by-iterative-paraphrasing) and [released collection](https://huggingface.co/collections/YixuanEvenXu/humanization-by-iterative-paraphrasing) expose actual adapters, including Qwen 8B/14B and Llama 70B. Verified public metadata:

- `YixuanEvenXu/Qwen3-8B-Base-HIP-adapter@fed91759ae9237a7d06ceaaa4b0174c8c9998ca1`, Apache-2.0 card.
- `YixuanEvenXu/Qwen3-14B-Base-HIP-adapter@1ea1ba7672897b4aadf47832dc0bc123a6275165`, Apache-2.0 card.

Adapters require the exact matching base, tokenizer, inference policy, and combined license review. They are not standalone tiny models. No weights were downloaded or loaded here.

### DIPPER: useful controlled baseline, not a new breakthrough

[DIPPER card](https://huggingface.co/kalpeshk2011/dipper-paraphraser-xxl), revision `c1fbf7a958a2aab022e9e6f81f7a3139f9e6ee3c`, Apache-2.0, T5-XXL 11B. Context and lexical/order controls make it mechanistically useful for a controlled-diversity comparison. It is a seq2seq model, not a causal-chat drop-in. PAR3 literary translation training creates domain mismatch; historical detector findings do not establish current target transfer. BF16 parameter storage alone is roughly 22 GB before runtime overhead, so a default small Colab GPU fit must not be assumed. [Official implementation](https://github.com/martiansideofthemoon/ai-detection-paraphrases).

### QCPG: cheaper control ablation

[IBM QCPG card](https://huggingface.co/ibm-research/qcpg-sentences), revision `2313b99e0544837171c9883a423d3faec854abf5`, Apache-2.0 T5-based sentence model; [official implementation](https://github.com/IBM/quality-controlled-paraphrase-generation). Separate semantic, lexical, and syntactic controls make it a useful ablation of whether controlled diversity improves the copying–fidelity frontier. The authors explicitly warn that controls are imperfect and need monitoring/filtering. Sentence training does not establish document coherence or detector transfer. Inspect old serialized checkpoint loading and runtime compatibility before execution.

### ParaMNMT: method worth studying, not a ready production candidate

[ACL 2026 paper](https://aclanthology.org/2026.acl-long.783/), [full paper](https://aclanthology.org/2026.acl-long.783.pdf): bidirectional multilingual translation reused for same-language paraphrasing, with copy/not-copy features controlling diversity. Authors report favorable semantic, fluency, and diversity results relative to their comparators. I did not establish a public ready-to-load checkpoint or official release repository. The transferable hypothesis is selective transformation: preserve claim-bearing tokens and relations while changing safe structural material. That is different from indiscriminate low-overlap constraints. No current detector result follows from the paper’s paraphrase metrics.

## 5. Why impressive detector headlines are insufficient

[StealthRL v3](https://arxiv.org/html/2602.08934v3), dated October 23, reports different headline results from older indexed snippets. The latest results include mean TPR 0.024 at 1% FPR and explicitly discuss quality limitations. Training/held-out detector transfer is not evidence for the current GPTZero endpoint. Use the exact version and denominator, not an older “99.9%” search snippet.

[HALO](https://arxiv.org/html/2609.31876v1) is an expensive orchestration research direction, not a cheap humanizer replacement: reported API costs can reach 30 times its comparator, before GPU costs. Pangram mean confidence is not document pass rate, and factual grounding is not immutable-source equivalence. Existing Redraft research already covers this lane; do not run it merely because its prose metrics look favorable.

A [vendor-run 2026 comparison](https://textpulse.ai/research/ai-humanizer-comparison) is useful as a warning about objectives, not a trustworthy vendor ranking. Its cosine-based “meaning” metric is not the percentage of claims preserved; unequal successful outputs and vendor conflicts further limit conclusions. Joint quality-and-detection outcomes are more informative than selecting the lowest detector score, but the joint quality gate must itself be valid.

Current [GPTZero paraphrase documentation](https://support.gptzero.me/articles/5593633457-how-does-gptzero-detect-ai-paraphrasing-and-ai-bypassers) describes an evolving paraphrase/bypass component. Its [limitations page](https://support.gptzero.me/articles/1787085022-what-are-the-limitations-of-gptzeros-ai-classifier) distinguishes document, paragraph, and sentence reliability. Treat vendor claims as claims, not independently reproduced guarantees. A result against a prior generation or an unrelated open detector cannot be relabeled a current target pass.

## 6. Falsifiable experiment that can actually move the project forward

### First: judge calibration, not another model tournament

Use public retained source/output pairs, especially known omissions, plus source-family-disjoint controlled variants: exact copy, dropped secondary clause, changed number/unit, actor–recipient reversal, removed negation, may→will, lost attribution, merged entities, and invented causal link. Include genuine model failures separately from synthetic edits.

Compare existing similarity checks, MiniCheck, AlignScore, and a bidirectional scheme. Measure false acceptance separately for each critical error class, uncertainty/abstention, and source-coverage misses. Do not select a threshold on the eventual generator holdout. A verifier that misses critical errors stays diagnostic only.

[PAWS-Wiki](https://github.com/google-research-datasets/paws), with its [permissive license](https://github.com/google-research-datasets/paws/blob/master/LICENSE), supplies useful high-overlap role/order traps. The archived repository still links the data. Do not conflate PAWS-Wiki with differently sourced PAWS-QQP. [LLM-AggreFact](https://github.com/Liyan06/MiniCheck) adds realistic source-support cases, but constituent rights require review and it is not an omission benchmark.

### Next: isolate architecture from model identity

Primary two-arm comparison: existing pinned generator/standard rewrite versus the same generator/source-backed paragraph editing. Hold source families, decoding configuration, maximum total generated tokens, and number of sampled candidates fixed. Ledger generation consumes budget if performed by the model; record it. A repair arm can follow, but its additional calls/tokens must either replace another arm’s allowed budget or be reported as a separate higher-cost condition.

Use the project’s already proposed fresh small pilot to detect gross failure, then power a larger held-out test around the observed paired effect. A dozen passages cannot establish reliability or superiority. Keep first samples, raw failures, all repairs, and all exclusions. No detector-feedback resampling or silent denominator shrinkage. Respect reserved/charged source-family histories and do not rerun another agent’s assigned cases.

Blind human evaluation should cover critical claim preservation, readability/style preference, useful transformation, and correction effort. Report exact-copy frequency, changed spans, source coverage, unsupported assertions, and length separately. An exact-copy control anchors the fidelity ceiling but must not be counted as a useful rewrite win.

Add source-answerable questions covering secondary details and qualifications. [Agrawal and Carpuat](https://aclanthology.org/2024.tacl-1.24/) show that simplification can lose information recoverable through reading-comprehension questions; this motivates an additional utility check, not a detector metric.

Pre-register a practically meaningful improvement target, confidence intervals, and critical-error noninferiority before the holdout. For example, halve omission/unsupported-assertion frequency without increasing critical errors or materially harming blinded readability—but select margins with observed baseline rates and sample-size feasibility rather than declaring a small pilot conclusive.

### Target detector phase

Only after quality improves should an authorized, fresh, paired current-target evaluation test detection outcomes. Where target access is absent, label that endpoint **not measured**. Proxy diagnostics can screen hypotheses but must not substitute for it. Never imply universal detector evasion, plagiarism clearance, or permission to misrepresent authorship.

## 7. Execution and evidence status

Completed here: primary-source comparison, actual public artifact metadata/revision checks, licensing/runtime distinctions, and a reproducible next-experiment design. Not completed: inference, verifier calibration, model loading, GPU memory measurement, current-target evaluation, or production validation.

Immediate useful implementation scope is a local source-claim/coverage evaluation harness plus adversarial fixtures, followed by a controlled same-model architecture experiment. Avoid another large training job until that experiment establishes what the current system fails to preserve and whether a verifier can detect it.

Public HF metadata snapshots are adjacent JSON files in this directory. They contain public revision/license/file-list evidence only; no credentials, drafts, raw private instructions, or hidden material.

### Live-compute blocker reported by parent

The parent verified that official Colab CLI 0.7.5 exists, but the current environment is unauthenticated and no zero-charge execution path has been verified. The next live model experiment is blocked on authenticated access and a verified no-spending runtime; this report does not imply that CLI installation or model inference occurred. Offline evaluation-harness construction and public research remain useful independent work.
