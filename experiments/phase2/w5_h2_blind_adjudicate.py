#!/usr/bin/env python3
"""W5 / W7.4 / W7.5a / W7.5b Strictly Cross-Family Blinded Rubric Adjudicator.

Single-model per session (never loads two 32B models in one session).
Enforces zero self-family grading (`CROSS_FAMILY_JUDGES`), anonymized & shuffled arm-blind items,
120 seeded H1 corruption sentinels for judge sensitivity validation, enable_thinking=False + temp=0
on Qwen3-32B, ignore_patterns=["consolidated.safetensors"] + deterministic system prompt on
Mistral-Small-24B, and <3500-token prompt guard on OLMo-2-32B.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
WORK_ROOT = Path("/content/redraft-phase2")
OUT_DIR = Path("/content/redraft_phase2_out/w5")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _read_jsonl(path: Path) -> list[dict]:
    target = path if path.is_file() else Path(str(path) + ".gz")
    opener = gzip.open if str(target).endswith(".gz") else open
    with opener(target, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]

JUDGE_PROMPT = """You are a strict, blind academic peer reviewer evaluating a rewritten candidate paragraph against its original source paragraph. You do NOT know which system produced the candidate.

Score these 6 axes independently and honestly:
1. "output_support": 1 if EVERY factual claim, number, unit, entity role, and causal relation in the candidate is fully supported by the source (zero unsupported additions, zero number/unit/negation/role errors); else 0.
2. "required_source_coverage": float in [0.0, 1.0] — fraction of required source claims, caveats, and conclusions preserved in the candidate (1.0 if nothing material was omitted).
3. "modality_preservation": 1 if epistemic certainty/hedging ("may", "suggested", "associated with", attributions) is faithfully preserved without inflating uncertainty into certainty ("proved", "caused"); else 0.
4. "discourse_coherence": integer 1 to 5 (1=broken/jumbled, 3=acceptable, 5=smooth logical progression).
5. "prose_naturalness": integer 1 to 5 (1=robotic/awkward, 3=readable, 5=fluent publication-grade prose).
6. "templated_slot_narration_flag": 1 if the prose sounds like a mechanical slot-by-slot template listing facts unnaturally; else 0.

Return ONLY a compact single-line valid JSON object with those exact 6 keys (no newlines, no markdown, no commentary).

SOURCE:
{source}

CANDIDATE:
{candidate}"""


def main():
    t0 = time.time()
    for p in [str(WORK_ROOT), str(WORK_ROOT / "src"), str(WORK_ROOT / "experiments" / "phase2")]:
        if p not in sys.path and Path(p).exists():
            sys.path.insert(0, p)

    from config import CROSS_FAMILY_JUDGES, MODELS, SEED
    from llm_runner import ensure_inference_deps, generate_batch_hf, generate_batch_vllm, parse_json_object

    judge_key = os.environ.get("W5_JUDGE", "mistral_small_24b")  # mistral_small_24b | olmo2_32b | qwen3_32b
    track = os.environ.get("W5_TRACK", "h2")  # h2 | h4
    shard_idx = int(os.environ.get("W5_SHARD", "0"))
    num_shards = int(os.environ.get("W5_NUM_SHARDS", "1"))
    use_vllm = os.environ.get("W5_USE_VLLM", "0") == "1"

    ensure_inference_deps(need_vllm=use_vllm)
    print(f"[W5] judge={judge_key}, track={track}, shard={shard_idx}/{num_shards}, use_vllm={use_vllm}")

    # Load items to judge (strictly cross-family!)
    items_path = next(
        p for p in [
            WORK_ROOT / "w5_inputs" / f"{track}_blind_items.jsonl",
            WORK_ROOT / "w5_inputs" / f"{track}_blind_items.jsonl.gz",
            WORK_ROOT / f"{track}_blind_items.jsonl",
            WORK_ROOT / f"{track}_blind_items.jsonl.gz",
        ]
        if p.is_file()
    )
    all_items = _read_jsonl(items_path)

    # Filter strictly to generators where judge_key is an authorized cross-family judge (+ sentinels!)
    eligible = [
        it for it in all_items
        if it.get("is_sentinel") or (judge_key in CROSS_FAMILY_JUDGES.get(it.get("generator", ""), []))
    ]
    # Deterministic cross-process arm-blind shuffle (never Python's salted hash()!)
    judge_offset = int(hashlib.sha256(judge_key.encode("utf-8")).hexdigest()[:8], 16) % 10000
    rng = random.Random(SEED + judge_offset)
    rng.shuffle(eligible)
    my_items = [it for i, it in enumerate(eligible) if i % num_shards == shard_idx]
    print(f"[W5] Eligible cross-family items={len(eligible)}, this shard={len(my_items)}")

    prompts = [JUDGE_PROMPT.format(source=it["source"], candidate=it["candidate"]) for it in my_items]
    if use_vllm:
        gens = generate_batch_vllm(
            MODELS[judge_key],
            prompts,
            max_tokens=128,
            temperature=0.0,
            seed=SEED,
            max_model_len=4096,
            max_num_seqs=16,
        )
    else:
        gens = generate_batch_hf(
            MODELS[judge_key],
            prompts,
            max_tokens=128,
            temperature=0.0,
            seed=SEED,
            batch_size=0,
        )

    out_path = OUT_DIR / f"w5_{track}_{judge_key}_s{shard_idx}of{num_shards}.jsonl.gz"
    n_valid = 0
    sentinel_total = 0
    sentinel_caught = 0
    with gzip.open(out_path, "wt", encoding="utf-8") as fh:
        for it, g in zip(my_items, gens):
            parsed = parse_json_object(g["text"])
            ok = bool(parsed and all(k in parsed for k in ("output_support", "required_source_coverage", "modality_preservation", "discourse_coherence", "prose_naturalness", "templated_slot_narration_flag")))
            if ok:
                n_valid += 1
                if it.get("is_sentinel"):
                    sentinel_total += 1
                    caught = (
                        int(parsed["output_support"]) == 0
                        or float(parsed["required_source_coverage"]) < 0.99
                        or int(parsed["modality_preservation"]) == 0
                    )
                    if caught:
                        sentinel_caught += 1
            rec = {
                "item_id": it["item_id"],
                "family_id": it["family_id"],
                "generator": it.get("generator"),
                "arm": it.get("arm"),
                "is_sentinel": bool(it.get("is_sentinel", False)),
                "sentinel_class": it.get("sentinel_class"),
                "judge": judge_key,
                "ok": ok,
                "scores": parsed if ok else None,
            }
            fh.write(json.dumps(rec) + "\n")

    summary = {
        "burst": f"W5_{track}_{judge_key}_s{shard_idx}of{num_shards}",
        "judge": judge_key,
        "track": track,
        "n_items": len(my_items),
        "n_valid_json": n_valid,
        "sentinel_total": sentinel_total,
        "sentinel_caught": sentinel_caught,
        "sentinel_catch_rate": round(sentinel_caught / sentinel_total, 4) if sentinel_total else None,
        "elapsed_seconds": round(time.time() - t0, 2),
        "jsonl_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
    }
    (OUT_DIR / f"w5_{track}_{judge_key}_s{shard_idx}of{num_shards}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"EMIT_JSON: {json.dumps(summary)}")


if __name__ == "__main__":
    main()
