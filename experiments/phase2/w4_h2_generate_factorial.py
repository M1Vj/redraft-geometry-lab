#!/usr/bin/env python3
"""W4.1–W4.5 H2 6-Arm Source-Obscured Semantic-Ledger Factorial Generation.

Runs 120 families x 6 arms (A0-A5) per generator family (`qwen35_9b`, `olmo3_7b`, `mistral_7b`),
plus Phase 1 regression fixtures (`quality_pilot_v1.json`, `source_obscured_v1.json`) on `qwen35_9b`.
Computes deterministic surface anchoring, A5 distractor intrusion, and literal/cue
fidelity metrics directly, writing fsynced `events.jsonl`.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
WORK_ROOT = Path("/content/redraft-phase2")
OUT_DIR = Path("/content/redraft_phase2_out/w4")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _read_jsonl(path: Path) -> list[dict]:
    target = path if path.is_file() else Path(str(path) + ".gz")
    opener = gzip.open if str(target).endswith(".gz") else open
    with opener(target, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main():
    t0 = time.time()
    for p in [str(WORK_ROOT), str(WORK_ROOT / "src"), str(WORK_ROOT / "experiments" / "phase2")]:
        if p not in sys.path and Path(p).exists():
            sys.path.insert(0, p)

    from config import MODELS, SEED
    from llm_runner import ensure_inference_deps, generate_batch_hf, generate_batch_vllm
    from redraft_geometry_lab.ablation import (
        PHASE2_ARMS,
        build_phase2_prompt,
        copied_ngrams,
        deterministic_fact_audit,
        distractor_intrusion_rate,
        ngram_overlap_rate,
        sha256_text,
        word_sequence_similarity,
    )

    gen_key = os.environ.get("W4_GENERATOR", "olmo3_7b")  # qwen35_9b | olmo3_7b | mistral_7b
    shard_idx = int(os.environ.get("W4_SHARD", "0"))
    num_shards = int(os.environ.get("W4_NUM_SHARDS", "1"))
    use_vllm = os.environ.get("W4_USE_VLLM", "0") == "1"

    ensure_inference_deps(need_vllm=use_vllm)

    ledger_path = next(
        p
        for p in [
            WORK_ROOT / "w3" / "h2_ledgers_merged_120.jsonl",
            WORK_ROOT / "w3" / "h2_ledgers_merged_120.jsonl.gz",
            Path("/content/redraft_phase2_out/w3/h2_ledgers_merged_120.jsonl"),
            Path("/content/redraft_phase2_out/w3/h2_ledgers_merged_120.jsonl.gz"),
        ]
        if p.is_file()
    )
    all_families = _read_jsonl(ledger_path)
    all_families.sort(key=lambda r: r["family_id"])
    my_families = [r for i, r in enumerate(all_families) if i % num_shards == shard_idx]
    print(f"[W4] generator={gen_key}, shard={shard_idx}/{num_shards}, families={len(my_families)}, use_vllm={use_vllm}")

    jobs = []
    for fam_i, row in enumerate(my_families):
        if not row.get("extractor_ok"):
            continue
        # Counterbalanced arm ordering per family
        arm_order = list(PHASE2_ARMS)
        rot = fam_i % len(arm_order)
        arm_order = arm_order[rot:] + arm_order[:rot]
        for arm in arm_order:
            prompt = build_phase2_prompt(row, arm)
            jobs.append({"row": row, "arm": arm, "prompt": prompt})

    # Combine Phase 1 regression fixtures into the same single model load on qwen35_9b shard 0
    p1_qp = WORK_ROOT / "experiments" / "fixtures" / "quality_pilot_v1.json"
    p1_so = WORK_ROOT / "experiments" / "fixtures" / "source_obscured_v1.json"
    p1_bundle = None
    prompts = [j["prompt"] for j in jobs]
    if gen_key == "qwen35_9b" and shard_idx == 0 and p1_qp.is_file() and p1_so.is_file():
        sys.path.insert(0, str(WORK_ROOT / "experiments"))
        import quality_pilot as qp_mod
        import source_obscured_ablation as so_mod

        qp_data = qp_mod.load_fixture(p1_qp)
        qp_manifest = qp_mod.make_manifest(qp_data)
        so_data = json.loads(p1_so.read_text(encoding="utf-8"))
        so_compiled = so_mod.compile_experiment(so_data)
        p1_prompts = [it["prompt"] for it in qp_manifest["intended"]] + [j["prompt"] for j in so_compiled["jobs"]]
        p1_bundle = (qp_data, qp_manifest, so_data, so_compiled, len(prompts))
        prompts.extend(p1_prompts)

    max_tok = int(os.environ.get("W4_MAX_TOKENS", "360"))
    print(f"[W4] Generating {len(prompts)} outputs with {gen_key} (max_tokens={max_tok})...", flush=True)
    if use_vllm:
        all_gens = generate_batch_vllm(MODELS[gen_key], prompts, max_tokens=max_tok, temperature=0.0, seed=SEED)
    else:
        all_gens = generate_batch_hf(MODELS[gen_key], prompts, max_tokens=max_tok, temperature=0.0, seed=SEED, batch_size=0)
    gens = all_gens[: len(jobs)]

    out_path = OUT_DIR / f"w4_gen_{gen_key}_s{shard_idx}of{num_shards}.jsonl.gz"
    n_refusal = 0
    n_a5_intrusion = 0
    with gzip.open(out_path, "wt", encoding="utf-8") as fh:
        for job, g in zip(jobs, gens):
            row = job["row"]
            arm = job["arm"]
            text = g["text"]
            is_refusal = "CANNOT_DRAFT" in text or len(text.split()) < 10
            if is_refusal:
                n_refusal += 1
            det = deterministic_fact_audit(row["source"], text)
            a5_int = distractor_intrusion_rate(row["neutral_distractor"], text, row["source"]) if arm == "A5_obscured_length_matched" else None
            if a5_int and a5_int["has_intrusion"]:
                n_a5_intrusion += 1
            rec = {
                "id": f"{row['family_id']}__{gen_key}__{arm}",
                "family_id": row["family_id"],
                "genre": row["genre"],
                "split": row["split"],
                "is_gold_audit_30": row["is_gold_audit_30"],
                "extractor_model": row["extractor_model"],
                "generator": gen_key,
                "arm": arm,
                "prompt_sha256": sha256_text(job["prompt"]),
                "output": text,
                "output_sha256": sha256_text(text),
                "input_tokens": g["input_tokens"],
                "output_tokens": g["output_tokens"],
                "finish_reason": g["finish_reason"],
                "is_refusal": is_refusal,
                "exact_copy": text.strip() == row["source"].strip(),
                "word_seq_similarity": round(word_sequence_similarity(row["source"], text), 5),
                "overlap_4gram": round(ngram_overlap_rate(row["source"], text, 4), 5),
                "overlap_5gram": round(ngram_overlap_rate(row["source"], text, 5), 5),
                "copied_8gram_count": len(copied_ngrams(row["source"], text, 8)),
                "deterministic_audit": det,
                "a5_distractor_intrusion": a5_int,
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "burst": f"W4_{gen_key}_s{shard_idx}of{num_shards}",
        "generator": gen_key,
        "n_generations": len(jobs),
        "n_refusals": n_refusal,
        "n_a5_intrusion": n_a5_intrusion,
        "elapsed_seconds": round(time.time() - t0, 2),
        "jsonl_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
    }

    # Emit Phase 1 regression receipt from the same single model pass
    if p1_bundle is not None:
        qp_data, qp_manifest, so_data, so_compiled, p1_offset = p1_bundle
        p1_gens = all_gens[p1_offset:]
        p1_records = []
        n_qp = len(qp_manifest["intended"])
        for it, g in zip(qp_manifest["intended"], p1_gens[:n_qp]):
            src = next(s["source"] for s in qp_data["sources"] if s["id"] == it["source_id"])
            p1_records.append({
                "suite": "quality_pilot_v1", "id": it["id"], "arm": it["arm"],
                "output": g["text"], "output_tokens": g["output_tokens"],
                "overlap_5gram": round(ngram_overlap_rate(src, g["text"], 5), 5),
                "word_seq_similarity": round(word_sequence_similarity(src, g["text"]), 5),
                "deterministic_audit": deterministic_fact_audit(src, g["text"]),
            })
        for j, g in zip(so_compiled["jobs"], p1_gens[n_qp:]):
            src = next(s["source"] for s in so_data["sources"] if s["family_id"] == j["family_id"])
            p1_records.append({
                "suite": "source_obscured_v1", "id": f"{j['family_id']}/{j['arm']}", "arm": j["arm"],
                "output": g["text"], "output_tokens": g["output_tokens"],
                "overlap_5gram": round(ngram_overlap_rate(src, g["text"], 5), 5),
                "word_seq_similarity": round(word_sequence_similarity(src, g["text"]), 5),
                "deterministic_audit": deterministic_fact_audit(src, g["text"]),
            })
        p1_receipt = {"model": MODELS[gen_key]["repo_id"], "revision": MODELS[gen_key]["revision"], "n_calls": len(p1_records), "records": p1_records}
        (OUT_DIR / "phase1_regression_receipt.json").write_text(json.dumps(p1_receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        summary["phase1_regression_calls"] = len(p1_records)

    (OUT_DIR / f"w4_gen_{gen_key}_s{shard_idx}of{num_shards}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"EMIT_JSON: {json.dumps(summary)}")


if __name__ == "__main__":
    main()
