# Project journal

Compact handoff for Redraft Geometry Lab. Read this first, then open the linked evidence needed for the next task. This file is context, not authorization to run experiments or merge work.

## Current state

Checked 2026-11-28 against `main` at [`23e2d69`][current-main]. This is private experimental research on faithful revision, discourse structure and text geometry.

- **Main** contains the foundational geometry prototype ([PR #1][pr1]), quality-only paired pilot ([PR #2][pr2]) and MiniLM/E5 CPU smoke with bounded-memory artifact hashing ([PR #3][pr3]). Start with [validation](docs/validation.md), the [pilot runtime contract](docs/quality-pilot-runtime.md) or the [encoder smoke record](examples/CROSS-ENCODER-SMOKE.md).
- **[PR #4][pr4]** remains a separate draft at [`abacd6f`][head4]. It adds the source-visible/obscured × original/alternative-order [ablation][ablation4] and [held-out evaluation protocol][protocol4].

Re-fetch branch and PR state before continuing. The linked commits identify the snapshots used for this handoff.

## Decisions and evidence limits

- Keep factual support, source coverage, uncertainty, coherence and naturalness separate from detector observations. The [later evaluation addendum][protocol4] supersedes the earlier ablation's single-target framing: no GPTZero API is required or sought; no finite evaluation proves success against all detectors.
- Geometry diagnostics and tiny encoder smoke results establish pipeline behavior and limitations, not human/AI separation, semantic equivalence or writing quality. High embedding similarity is not factual fidelity. [Rationale][readme1]
- #2's original question is whether a supplied source-backed claim plan helps. #4 instead tests source exposure and order; hiding #2's SOURCE section alone would leave its verbatim claim ledger visible. These experiments answer different questions. [Design][ablation4]
- #3's hashing update preserves manifests and existing measurements. Its record reports 46 tests on Python 3.12/3.13 and a synthetic allocation probe, not fresh model acceptance or minimum-runtime coverage. [Evidence][smoke3]
- #2's GPU preflight/generation and #4's generation, human semantic review, generated-output review and held-out evaluation remain uncompleted in the cited records. A schema-valid plan or an agent review is not human-verified fidelity or compute permission. [Pilot limits][runtime2] · [Ablation limits][ablation4]
- Preserve every registered failure and unknown outcome. A started #2 attempt without completion is unknown, not permission to retry. Do not edit or replace raw outputs to conceal attempts. [Attempt records][runtime2]

## Next useful work

1. Pick one research question and its exact branch. Confirm the latest PR body, head, base and working-tree changes before editing; preserve other branches.
2. For #3, the recorded verification gaps include Python 3.11 coverage and fresh real-artifact/model acceptance. Run only the specifically authorized, available portion; neither is established by the hashing tests.
3. For #4, complete human source/ledger review and preregister the source-family/generator/domain/time holdouts before any separately authorized generation. Keep missing evaluation cells explicitly unmeasured.
4. For #2, retain the offline dry-run path until compute, cache, dependencies and budget are actually authorized and verified. Its fake-backend tests do not prove GPU fit.
5. Before integrating any draft, review its exact diff, base/stack relationship, checks and deployment side effects. The journal addition does not merge, rebase or endorse the research drafts.

## Validation and resumption

This journal-only change checks documentation structure, local/pinned-link targets and the two-file diff. It does **not** rerun research tests, model extraction, generation or detector evaluation. Historical counts belong to the linked records and must not be relabeled as results of this change.

On current main, with compatible dependencies available, run `PYTHONPATH=src python -m unittest discover -s tests -v` from the repository root. The PR #4 compiler tests run with `python -m unittest discover -s tests -p test_source_obscured_ablation.py -v` on that branch. Actual extractors and generation commands have separate resource and authorization requirements.

The verified main and PR trees contain no tracked workflow or conventional deployment configuration. External integrations require separate inspection.

## Keep this efficient

- At a meaningful checkpoint or handoff, update **Current state** and **Next useful work**, then add one short dated entry: outcome/decision, exact head, checks actually run, blocker and next step, with source links.
- Distinguish observed results from inherited reports, plans and unknowns. Link detailed receipts rather than copying logs, transcripts or repeated status narration.
- Keep the active journal under roughly 150 lines. Move older detail into dated files under `docs/journal/` when needed, retaining an index and unresolved decisions here. Never erase a failure or superseded conclusion without a traceable correction.
- Do not put credentials, tokens, private corpora, raw participant data or unrelated personal context here.

## Entries

### 2026-12-03 — Check the installed entry point separately

[Issue #11](https://github.com/M1Vj/redraft-geometry-lab/issues/11) tracks the gap after `c5f7db6e4fb61bf38689ee11cfecaf0025b8f115`: source imports alone did not verify an installed wheel. Two local builds reconstructed from the pinned CLI source closure agreed at SHA-256 `5f030f57fe9b9a903e6579fe23a1a8912dbae3221cc49e6b9da7433280d08a12` when given one fixed timestamp; both installed launchers accepted the synthetic fixture and reported ordinary bad JSON cleanly outside the checkout. This was a subset rehearsal on Python 3.12.16, not a release or a full-tree minimum-runtime result. The new CI step tests the actual checkout independently. No package was published or model run.

### 2026-12-03 — Report local JSON decoder limits consistently

[Issue #9](https://github.com/M1Vj/redraft-geometry-lab/issues/9) covers a CLI error-reporting gap at `7bf5d03481b209d5c40f02445f52f7d29ba0298a`. Simulated decoder limit exceptions now return the existing input-error format, without relaxing limits or masking downstream exceptions. All nine local CLI tests passed on Python 3.12.16; an ordinary malformed file still returned exit 2. No models or research artifacts were used.

### 2026-12-03 — Fix small-distance correlation

[Issue #7](https://github.com/M1Vj/redraft-geometry-lab/issues/7) reproduces a software bug at `507e23a444a32ed22abecfdce4a89b1c0f6c6552`: a fixed norm-product cutoff returned null on varying synthetic distances. The fix keeps true constant and insufficient cases undefined. The focused 14 geometry tests pass on Python 3.12.16 and NumPy 2.3.5. This is an offline software check only; historical results and model artifacts are untouched. The required minimum-runtime run verifies the exact PR candidate separately.

### 2026-11-05 — Establish the handoff map

Added a compact journal and README pointer from the README-only main snapshot. Verified authenticated ownership, all four open draft heads/bases and their source documents; no project journal existed in the inspected trees. This change leaves the research branches and main unchanged until separately integrated. Next: review this documentation draft, then resume one research task using its branch-specific evidence.

[current-main]: https://github.com/M1Vj/redraft-geometry-lab/tree/23e2d69a05af3c718566045f6d0702f895ad0814
[pr1]: https://github.com/M1Vj/redraft-geometry-lab/pull/1
[pr2]: https://github.com/M1Vj/redraft-geometry-lab/pull/2
[pr3]: https://github.com/M1Vj/redraft-geometry-lab/pull/3
[pr4]: https://github.com/M1Vj/redraft-geometry-lab/pull/4
[head4]: https://github.com/M1Vj/redraft-geometry-lab/tree/abacd6f7f56d833869fdabc7d2ac6ab0f4d83638
[readme1]: https://github.com/M1Vj/redraft-geometry-lab/blob/9dbb863f48e47bc9aaad17ca26761bc834a02736/README.md
[runtime2]: https://github.com/M1Vj/redraft-geometry-lab/blob/8e11c4e3a8d60ad26c5f83de823a52a4a066c03d/docs/quality-pilot-runtime.md
[smoke3]: https://github.com/M1Vj/redraft-geometry-lab/blob/5771282dffd01d781a020e7d4a90e6ca4144631f/examples/CROSS-ENCODER-SMOKE.md
[ablation4]: https://github.com/M1Vj/redraft-geometry-lab/blob/abacd6f7f56d833869fdabc7d2ac6ab0f4d83638/docs/source-obscured-ablation.md
[protocol4]: https://github.com/M1Vj/redraft-geometry-lab/blob/abacd6f7f56d833869fdabc7d2ac6ab0f4d83638/docs/detector-family-heldout-protocol.md
