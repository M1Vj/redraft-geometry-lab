# Prior Revision Prototype Notes: Failure Mechanisms and Bounded Interventions

> **Scope Note:** This methodological summary distills failure modes observed in earlier internal revision prototypes that motivated the Phase 2 experimental design. All Phase 2 benchmarks, scripts, and reported measurements in `redraft-geometry-lab` are independently constructed and 100% self-contained on public-license Hugging Face corpora.

## Bottom Line

Earlier diagnostic observations pointed primarily to model/objective mismatch and silent semantic drift rather than transport or quantization defects. Increasing precision, retrying blindly, or averaging noisy local scores did not resolve semantic corruption. These observations motivated testing preservation-first generation, structured semantic ledgers, and calibrated bidirectional verification under matched call budgets before adding geometry-guided tie-breaking.

## Observed Failure Modes That Shaped Phase 2

### 1. Complete Generation Can Still Fail Through Anchoring or Silent Drift

EOS-complete outputs with verified tokenizer and sampling configurations still exhibited near-verbatim copying (95%–100% unique 5-gram overlap or whitespace-only changes) alongside omission of substantive conclusions. Switching quantization precision (e.g., BF16 vs. Q8) did not uniformly eliminate mathematical or factual errors. Truncation alone therefore cannot explain revision failure.

### 2. Instruction Conflict Between Hedging Removal and Fact Preservation

Generic rewrite prompts that simultaneously ask models to cut hedging and preserve every fact create a direct conflict because scientific modality and uncertainty are part of the factual commitment. Phase 2 therefore retains a preservation-oriented baseline (`A0`) alongside structured 7-slot semantic-ledger arms (`A1`–`A5`) that explicitly encode `modality` and `conditions` under matched models, pinned revisions, samplers, source families, and call budgets.

### 3. Post-Hoc Repair Budgets Reveal Upstream Generation Weakness

Recurring failure modes included unit swaps (*percentage points* becoming *percent*), omitted standardization, altered association strength, narrowed scope, unsupported equivalence claims, and dropped conclusions. Enlarging post-hoc editorial repair caps masks poor first-pass fidelity rather than fixing it; Phase 2 instead measures first-pass fidelity directly on raw candidates across general open-weight instruction models.

### 4. Routing and Selection Must Be Benchmarked at Equal Compute

Alternating generators or selecting candidates adaptively across mismatched inputs cannot establish policy dominance. Phase 2 Track H4 evaluates complete selection policies (`S0`, `S1`, `S1b`, `S2`, `S3`) on identical source families and matched stochastic sampling budgets ($K = 3$), separating verifier gating (`S1b - S1`) from source-obscured drafting (`S2 - S1b`).

### 5. Local Proxy Success Does Not Equal Good Prose or General Fidelity

Cases that scored well on narrow automated proxies still exhibited severe readability defects (e.g., telegraphic fragments) or disagreed with independent checks. Phase 2 therefore keeps blinded cross-family fidelity/naturalness adjudication primary and strictly separates automated verifier scores, surface overlap, and representation geometry.

### 6. Length Boundaries Require Explicit Accounting

Outputs exceeding calibrated length windows or truncating silently distort denominator comparisons. Phase 2 tracks refusals, truncations, malformed JSON outputs, and abstentions explicitly in all-attempt denominators without silent exclusion.

## Resulting Phase 2 Experimental Checklist

1. Fresh, rights-cleared, family-disjoint public sources containing uncertainty, units, attribution, causality, and conclusions.
2. Preservation-oriented baseline versus visible and source-obscured ledger arms under fixed models, pinned revisions, sampling, and call budgets.
3. Explicit separation of commitment retention, unsupported claims, natural prose, non-copying transformation, and compute/verifier overhead.
4. Independent cross-family blinded rubric evaluation with seeded corruption sentinels and full failure accounting.
5. Rejection of any intervention that raises unsupported certainty, verbatim copying, or critical factual error.
