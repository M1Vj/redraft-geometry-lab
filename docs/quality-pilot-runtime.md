# Quality-only paired editing pilot

This is a runnable experiment harness, **not a trained model, a generated-output result, or evidence that Redraft now works**. It tests whether supplying a faithful claim ledger and discourse plan changes editing quality under a matched output-token ceiling. It makes no detector calls and allocates no cloud runtime.

## Experimental question and intervention

Four newly invented paragraphs contain quantities, roles, conditions, negation, attribution, and uncertainty. They are editing fixtures, not real scientific findings or private drafts. Every reference claim has an exact character span and quote. The treatment receives these **manually supplied** claims plus a proposed claim order; the baseline receives an ordinary preservation-oriented rewrite request. Both see the same source, model, revision, greedy decoding, thinking-disabled template, and 512-token output ceiling. Each arm gets exactly one generation attempt per source. The first arm alternates across sources.

This is an oracle-assisted intervention: success would not validate automatic claim extraction or prove the plan is optimal. The treatment has more input tokens, so the design matches output ceilings and call count, **not input tokens, actual output lengths, FLOPs, or elapsed cost**. Prompt token counts and elapsed times remain in the results. The plan is supplied in the prompt; no uncounted planning-model call occurs. Four sources are a functional pilot, not a powered superiority benchmark.

Blind reviewers score output support, required-source coverage, critical errors, readability, useful transformation, and correction burden separately. Copying can preserve facts without improving prose. Null scores mean unreviewed, never zero errors. The shuffled review file omits arm labels/prompts; retain the separate key with the experiment owner and do not send it to reviewers. Structural or textual clues can still reveal an arm, and the public fixed shuffle can be reconstructed from the code. Hand reviewers only the review export, not the key, runtime, or source code; this is review-label masking, not secure blinding.

## Verified runtime contract

Use `Qwen/Qwen3.5-9B` at immutable revision
`c202236235762e1c871ad0ccb60c8ee5ba337b9a`.

- The pinned [config](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/config.json) declares `Qwen3_5ForConditionalGeneration` and root type `qwen3_5`; this is not an assumption that an old `AutoModelForCausalLM` handles the multimodal checkpoint.
- Current [Transformers Qwen3.5 documentation](https://huggingface.co/docs/transformers/model_doc/qwen3_5) exposes the conditional-generation class and processor-based input contract. Some generic documentation examples name another model; the runner deliberately uses the actual pinned Qwen3.5-9B artifact.
- The pinned [chat template](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/chat_template.jinja) closes its empty thinking block when `enable_thinking=False`. The runner asserts that rendered suffix, tokenizes all eight prompts without truncation, and refuses any prompt above 4,096 tokens before loading weights.
- The [official model](https://huggingface.co/Qwen/Qwen3.5-9B) is Apache-2.0. Public parameter metadata implies approximately 19.31 GB parameter storage before inference overhead. No quantized substitute is silently selected.

The optional live adapter requires a compatible installed PyTorch CUDA/BF16 environment, Transformers exposing `Qwen3_5ForConditionalGeneration`, Hugging Face Hub, and Accelerate for device-map loading. There is no auto-install or claim that a specific dependency version has been GPU-tested here. Runtime versions, architecture, input-token counts, memory, and GPU name are recorded. `trust_remote_code=False` and `local_files_only=True` apply to all model/processor loads; offline environment flags are set. The Hub function named `snapshot_download` is used **only in local-files-only mode** to resolve an already cached snapshot; it does not authorize a download.

## Resource and authority gates

Generation requires explicit `--acknowledge-authorized-local-compute`; this flag records operator intent, **not billing verification or permission to start a paid machine**. Independently confirm the available machine is authorized and does not incur unapproved charges. Do not launch or purchase a Colab runtime through this harness.

The runner refuses CPU fallback, absent native BF16 CUDA support, less than 26 GiB free GPU memory, unknown host memory, or less than 8 GiB available host memory. These conservative floors are screening heuristics, not a measured fit guarantee. The exact revision and all indexed weight shards must already exist in the local Hugging Face cache. No fetch path exists in the runner. Hashes of available config/template/tokenizer files and shard sizes are recorded. Cache presence checks are not cryptographic verification of all weight bytes; use a trusted cache populated and verified separately.

Current cloud conditions reported during development—approximately 2.4 GiB free RAM and 2.8 GB disk—cannot host this experiment. Colab CLI authentication and a verified no-spending execution path are also absent. **Do not try loading the 9B weights here.** GPU preflight and inference remain unexecuted. The code's conditional-generation compatibility is source-verified, not runtime-proven.

## Run safely

From the repository root, the stdlib-only dry run needs no model dependencies and makes no network calls:

```sh
python experiments/quality_pilot.py --output /tmp/quality-pilot-dry-unique
python -m unittest discover -s tests -p test_quality_pilot.py -v
```

A dry run writes exact prompts, reference claims, immutable model/settings, and all eight intended records. It does **not** claim tokenization passed or fabricate generated outputs.

On an independently authorized, adequately provisioned machine with the complete exact-revision cache and compatible dependencies already installed:

```sh
python experiments/quality_pilot.py --mode preflight --output /tmp/quality-pilot-preflight-unique
# Only after inspecting the preflight evidence and confirming compute authority:
python experiments/quality_pilot.py --mode generate \
  --acknowledge-authorized-local-compute \
  --output /tmp/quality-pilot-live-unique
```

Preflight and live runs repeat checks; they do not resume one another. Use fresh output directories. Keep fixture/source-family run registration outside the harness so another fresh directory is not used to conceal repeat sampling. This implementation refuses directory reuse but cannot globally prevent an operator from manually running a fresh experiment again.

## Evidence, errors, and interruption

- `manifest.json`: sources, all intended arms, exact prompts/hashes, fixture hash, runner hash, fixed settings, and unknown outputs.
- `runtime.json`: completed runtime/tokenization preflight, not a quality verdict.
- `events.jsonl`: append-only, flushed/fsynced start/completion/error events. A start without a completion is an **unknown outcome**, not permission to retry.
- `result.json`: terminal summary when the process reaches normal completion; absence is not success.
- `blind-review.json`: all eight intended records, including failed/unattempted ones; no denominator shrinkage.
- `blind-key.json`: separate mapping; withhold from blind reviewers.

Raw generated token IDs and decoded text with special tokens are retained alongside the display output. EOS versus length/other stopping is recorded; an EOS-complete paragraph is not thereby faithful. The first generation exception stops the run without retry, preserving the failure and remaining unattempted records. A Python interruption retains the started/unknown record in the review export; a hard kill can interrupt export, in which case the fsynced journal is authoritative. Never infer that an absent completion consumed no compute.

Review every source/output manually before interpreting metrics. No automatic semantic checker or detector is called. Subsequent verifier calibration and a larger source-family-disjoint holdout are separate experiments.

## Validation status

Author validation: 14 stdlib/fake-backend unit and subprocess tests passed, including forbidden-network fakes, fixture corruption, exact eight-call accounting, stop-on-error, interruption-as-unknown, no overwrite, no-ack refusal, and a real `python -S` dry run. These tests verify harness behavior, **not model loading, tokenization, GPU fit, generated fidelity, or detector performance**. Independent review is required before publication; record its result separately rather than relabeling author tests as independent evidence.
