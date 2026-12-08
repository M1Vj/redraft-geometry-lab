# Validation evidence — 2026-11-01

## Executed software checks

Author environment: Python 3.12.14, NumPy 2.3.5, Linux CPU. `PYTHONPATH=src python -m unittest discover -s tests -v` currently passes 31 test methods, including multiple subcases and actual subprocess CLI calls. Counts are not independent product examples.

Coverage includes:

- Explicit ordered-versus-cloud synthetic ablation, orthogonal rotation and positive row-scale invariance, cross-dimensional relation comparison.
- Hand-computed square-cloud rank 2 and turn angle pi/2; constant clouds and unavailable lags/turns remain explicit.
- Complete declared coverage, span alignment, ID/hash mismatch, zero vectors, NaN/Inf, huge integers, extra metadata, malformed record instances and unsafe plan input refusals.
- Source-family partition isolation and deterministic row-order behavior; equal-family versus row-weighted bootstrap distinction.
- Required source claims, source-span bounds, dependency-respecting discourse order, matched declared budgets and detector-blind review contract.
- CLI commands analyze, compare, split, bootstrap, validate-plan and prompt; invalid input, duplicate JSON keys and private path redaction.

Independent audit runs 180 randomized n/d cases and 1,442 numerical/structural assertions, plus adversarial cases and six temporary mutations. These overlap author tests and are not additive performance observations. The audit found and prompted corrections for huge-integer conversion, malformed review lists, accidental metadata/key echoing, resource bounds and direct-dataclass validation. Final exact-byte review receipt is maintained outside the source tree and summarized in the PR.

## Synthetic ablation

`examples/synthetic-ablation-results.json` records manually constructed vectors. Permutation preserves cloud statistics but changes lag-1 path distance. Orthogonal rotation preserves aligned pair distances. This proves intended mathematical behavior only. It does not establish a human/AI boundary, valid intrinsic dimensionality or better prose.

## Actual encoder smoke

[MiniLM smoke](../examples/MINILM-SMOKE.md) records pinned official all-MiniLM-L6-v2, actual CPU inference, full declared token coverage and exact artifacts. Five invented sentences were encoded, plus deliberate quantity and negation changes. Whole-paragraph cosine remains approximately 0.99890 and 0.99861 despite changed factual meaning. The frozen-vector sentence shuffle changes ordered measurements while preserving cloud aggregates.

This is real model execution, but not a corpus benchmark, a generation trial, calibrated semantic verifier or current detector test. The extraction environment uses NumPy 2.5.4 and torch 2.9.0+cpu; its full versions and hashes are in the receipt. No model assets, private prose or paid runtime are committed.

## Not executed / not established

- No language-model rewriting, training or optimization against geometry.
- No learned cross-space reconstruction or embedding inversion.
- No large labeled human/AI dataset, held-out-domain/generator results, or external empirical corpus replication (these were deferred to Phase 2).
- No native UI, live Redraft integration, current GPTZero access or model promotion.
- No Colab allocation, account authentication, external API generation or spending.
- No Python-version compatibility claim beyond the recorded lanes and no hosted CI pass implied by local tests.

The next experiment is [predeclared here](experiment.md). It remains subject to source rights, exact artifact readiness and bounded compute authorization. Software checks do not satisfy the experiment's success criterion.
