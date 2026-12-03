# Redraft Geometry Lab

Private research and advancement workspace for faithful revision, discourse structure, and text-representation geometry. This is an **executable research prototype**, not a trained humanizer, a validated human/AI detector, or evidence of detector bypass.

See the [project journal](JOURNAL.md) for current evidence, experimental limits and handoff notes.

The first implementation keeps two questions separate:

1. What changes when sentence embeddings are rearranged, and which measurements ignore order?
2. Can a proposed revision preserve its source claims and discourse dependencies under a controlled, equal-budget experiment?

It does not assume that a universal “human manifold” exists or that moving toward a detector's preferred region improves writing.

## Implemented now

- Strict, provenance-bearing sentence-embedding records: pinned encoder/tokenizer identifiers, complete declared token coverage, contiguous sentence spans, hashes, finite nonzero vectors and aligned IDs.
- Ordered trajectory diagnostics: lagged cosine distances, chord steps, turning angles, degenerate-step counts and endpoint distance.
- Order-invariant cloud baselines: pairwise distances, centered entropy effective rank and stable rank. These are **not intrinsic-dimension estimates**.
- Cross-encoder comparison through aligned within-space distance matrices, including different dimensions. Unrelated coordinates are never subtracted or fitted on the evaluated document.
- Deterministic source-family splits and paired **equal-family** bootstrap intervals.
- An executable preservation-first prompt/experiment contract with required claims, protected literals, qualifications, matched declared budgets, proposed discourse order and precedence constraints.
- [Executed pinned MiniLM CPU smoke](examples/MINILM-SMOKE.md) on invented prose: quantity/negation corruption retains near-one cosine, directly demonstrating a fidelity limitation.
- File-only CLI, synthetic ablation and real subprocess tests. No inference, network or payment call exists in the core package.

The plan validator checks declarations, not their truth. A valid plan does not authorize compute or establish that a generator follows it. The prompt builder produces a prompt, **not generated prose**.

## Quick start

Python 3.11+ and NumPy 2.x are declared. The initial tested environment is documented in [validation](docs/validation.md); other versions are not thereby verified.

The [minimum-runtime workflow](.github/workflows/minimum-runtime.yml) checks PRs and pushes to `main` with Python 3.11.18 and the [hash-pinned NumPy 2.0.0 Linux x86_64 wheel](tests/minimum-runtime-linux-x64.txt). It runs the checkout’s source tests through `PYTHONPATH=src` in a clean virtual environment and fails if discovery drops below the original 80 tests or anything is skipped or marked as an expected failure. A separate step uses a [hash-pinned build tool](tests/minimum-build-runtime.txt), builds and installs one local wheel with timestamps pinned to the checkout revision, and invokes its console command outside the checkout on a synthetic record and on invalid JSON. It does not publish a package or validate other platforms, version combinations, or model inference.

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
redraft-geometry analyze examples/synthetic-record.json
redraft-geometry compare examples/synthetic-record.json examples/synthetic-rotated-record.json
redraft-geometry validate-plan examples/revision-plan.json
redraft-geometry prompt examples/revision-plan.json
redraft-geometry split examples/family-rows.json
redraft-geometry bootstrap examples/paired-outcomes.json
```

Without installation, use `PYTHONPATH=src python -m redraft_geometry_lab.cli` in place of `redraft-geometry`. Every command reads local JSON and writes JSON to stdout. Invalid inputs return exit 2; no fallback result is invented. Input size is capped at 20 MiB, records at 1024 units and 8192 dimensions. These are implementation resource bounds, not statistically justified sample sizes.

## Research and design

- [Geometry research and prior art](docs/geometry-research.md): topology, representation trajectories, cross-space comparisons, confounds and falsifiable experiments.
- [Rewrite architecture and model evidence](docs/rewrite-research.md): claim preservation, bidirectional verification and alternatives to score-driven retries.
- [Recent project identification correction](docs/source-audits/recent-project-identification-addendum.md): PARSEC J10/J10b includes a frozen ModernBERT embedding detector; CANDID contains latent query-to-phrase retrieval. No unbanked result is inferred.
- [Existing THESIS detector audit](docs/source-audits/thesis-geometry-source-audit.md): exact implementation, invalidated results and extractor pitfalls. Private-source links require owner access.
- [Redraft failure-mechanism audit](docs/source-audits/redraft-failure-mechanisms.md): copying, claim drift, prompt conflict and interface distinctions.
- [Representation contract](docs/design.md), [experiment protocol](docs/experiment.md), [validation and remaining gaps](docs/validation.md).

All implementation is clean-room. No existing private corpus, private draft, model weights, credential, runtime session or raw detector payload is included. Research notes are synthesized, source-linked assessments, not licensed redistribution of the cited data or papers. No redistribution license has yet been selected for this new private repository.

## Limits that matter

- Synthetic geometry checks show mathematical behavior, **not human/AI separation** or useful writing improvements.
- Frozen-vector shuffling isolates metric order sensitivity. Re-encoding shuffled text is a different experiment; it changes contextual representations too.
- Sentence-local embeddings do not encode full discourse context. Overlapping windows mechanically smooth paths; different segmentation strategies need explicit ablations.
- Low copying, high geometric rank, low detector score and high cosine similarity are not semantic fidelity or readability.
- Similarity may stay high after negation, quantity or role changes. Coverage and output support require separate source-grounded review.
- Full model generation, calibrated semantic verification, blinded human evaluation, held-out generators/domains and current target-detector effectiveness are **not established**.
- This prototype does not allocate Colab resources, access another agent's runtime, change Redraft defaults or merge itself into production.
