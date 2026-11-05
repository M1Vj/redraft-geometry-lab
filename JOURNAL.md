# Project journal

Compact handoff for Redraft Geometry Lab. Read this first, then open the linked evidence needed for the next task. This file is context, not authorization to run experiments or merge work.

## Current state

Verified 2026-11-05 (UTC) against GitHub. This is private, experimental research on faithful revision, discourse structure and text geometry, not a validated humanizer or authorship detector.

- **Main:** [`350903f`][main] contains only the original README. Research code is on review branches, not on main.
- **[PR #1][pr1]**, open draft: foundational geometry/provenance/experiment prototype. Head [`9dbb863`][head1], branch `dot/geometry-research-prototype-20261102`, base `main`. Start with its [README][readme1] and [validation record][validation1].
- **[PR #2][pr2]**, open draft: guarded quality-only editing pilot and notebook. Head [`8e11c4e`][head2], branch `dot/quality-pilot-20261102`, based on #1 at `9dbb863`. See the [runtime contract][runtime2].
- **[PR #3][pr3]**, open draft: aligned MiniLM/E5 CPU smoke and bounded-memory artifact hashing. Head [`5771282`][head3], branch `dot/cross-encoder-smoke-20261101`, based on #1 at `9dbb863`. Its [smoke record][smoke3] separates historical encoder measurements from the later hashing-only update.
- **[PR #4][pr4]**, open draft: source-visible/obscured × original/alternative-order prompt experiment. Head [`abacd6f`][head4], branch `dot/source-obscured-ablation-20261102`, based directly on main. See the [ablation][ablation4] and later [evaluation addendum][protocol4].

These are separate branches. #2 and #3 are siblings, not successive stages, and #4 does not contain #1–#3. Do not infer that checking out main or one draft includes all research. Re-fetch branch/PR state before continuing; the hashes above identify this snapshot.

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

On #1/#2/#3, the documented core test command is `PYTHONPATH=src python -m unittest discover -s tests -v` with compatible dependencies already available. On #4 it is `python -m unittest discover -s tests -v`. These commands do not apply to the README-only main scaffold; inspect the selected branch's instructions first. Actual extractors and generation commands have separate resource/authorization requirements.

The main and four draft trees inspected for this snapshot contain no tracked workflow or conventional deployment configuration. This is not an exhaustive audit of external integrations, nor a hosted-CI pass. Check current status before publication or integration.

## Keep this efficient

- At a meaningful checkpoint or handoff, update **Current state** and **Next useful work**, then add one short dated entry: outcome/decision, exact head, checks actually run, blocker and next step, with source links.
- Distinguish observed results from inherited reports, plans and unknowns. Link detailed receipts rather than copying logs, transcripts or repeated status narration.
- Keep the active journal under roughly 150 lines. Move older detail into dated files under `docs/journal/` when needed, retaining an index and unresolved decisions here. Never erase a failure or superseded conclusion without a traceable correction.
- Do not put credentials, tokens, private corpora, raw participant data or unrelated personal context here.

## Entries

### 2026-11-05 — Establish the handoff map

Added a compact journal and README pointer from the README-only main snapshot. Verified authenticated ownership, all four open draft heads/bases and their source documents; no project journal existed in the inspected trees. This change leaves the research branches and main unchanged until separately integrated. Next: review this documentation draft, then resume one research task using its branch-specific evidence.

[main]: https://github.com/M1Vj/redraft-geometry-lab/tree/350903f5034cbccb0a258ce1833de3049a627bb4
[pr1]: https://github.com/M1Vj/redraft-geometry-lab/pull/1
[pr2]: https://github.com/M1Vj/redraft-geometry-lab/pull/2
[pr3]: https://github.com/M1Vj/redraft-geometry-lab/pull/3
[pr4]: https://github.com/M1Vj/redraft-geometry-lab/pull/4
[head1]: https://github.com/M1Vj/redraft-geometry-lab/tree/9dbb863f48e47bc9aaad17ca26761bc834a02736
[head2]: https://github.com/M1Vj/redraft-geometry-lab/tree/8e11c4e3a8d60ad26c5f83de823a52a4a066c03d
[head3]: https://github.com/M1Vj/redraft-geometry-lab/tree/5771282dffd01d781a020e7d4a90e6ca4144631f
[head4]: https://github.com/M1Vj/redraft-geometry-lab/tree/abacd6f7f56d833869fdabc7d2ac6ab0f4d83638
[readme1]: https://github.com/M1Vj/redraft-geometry-lab/blob/9dbb863f48e47bc9aaad17ca26761bc834a02736/README.md
[validation1]: https://github.com/M1Vj/redraft-geometry-lab/blob/9dbb863f48e47bc9aaad17ca26761bc834a02736/docs/validation.md
[runtime2]: https://github.com/M1Vj/redraft-geometry-lab/blob/8e11c4e3a8d60ad26c5f83de823a52a4a066c03d/docs/quality-pilot-runtime.md
[smoke3]: https://github.com/M1Vj/redraft-geometry-lab/blob/5771282dffd01d781a020e7d4a90e6ca4144631f/examples/CROSS-ENCODER-SMOKE.md
[ablation4]: https://github.com/M1Vj/redraft-geometry-lab/blob/abacd6f7f56d833869fdabc7d2ac6ab0f4d83638/docs/source-obscured-ablation.md
[protocol4]: https://github.com/M1Vj/redraft-geometry-lab/blob/abacd6f7f56d833869fdabc7d2ac6ab0f4d83638/docs/detector-family-heldout-protocol.md
