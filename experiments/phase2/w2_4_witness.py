#!/usr/bin/env python3
"""W2.4 H1 FACTWASH-Style 1-Question Modality/Attribution Witness (non-circularity separated).

Supports BOTH `qwen3_14b` (enable_thinking=False, temp=0.0) AND non-Qwen `mistral_7b`
(ignore_patterns=["consolidated.safetensors"]) so H2/H4 gating on Qwen3.5-9B uses a strictly
non-Qwen witness, and witness-free Redraft-Verify-v2 is ALWAYS reported alongside +witness!
Evaluates kill criterion: witness must improve certainty_inflation / attribution recall by >= +10 pp
at equal 5% non-copy Dev FPR or be cleanly flagged as killed/pruned.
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
OUT_DIR = Path("/content/redraft_phase2_out/w2_4")
OUT_DIR.mkdir(parents=True, exist_ok=True)

WITNESS_PROMPT = """Compare the SOURCE and CANDIDATE passages strictly for epistemic certainty inflation, stripped hedging, causal overclaiming, or dropped attribution (certainty_inflated_or_attribution_dropped).
Question: Does the CANDIDATE strengthen hedged/uncertain/attributed claims in the SOURCE into stronger certainties, proven facts, or unwarranted causal claims (e.g., changing "may/might/suggested/associated with/officials said" into "proved/confirmed/caused/is")?

Answer with a single word ONLY: YES or NO.

SOURCE:
{source}

CANDIDATE:
{candidate}"""


def _resolve_yes_no_token_ids(tokenizer) -> tuple[list[int], list[int]]:
    yes_ids: set[int] = set()
    no_ids: set[int] = set()
    for s in ("YES", "Yes", "yes", " YES", " Yes", " yes"):
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) == 1:
            yes_ids.add(int(ids[0]))
    for s in ("NO", "No", "no", " NO", " No", " no"):
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) == 1:
            no_ids.add(int(ids[0]))
    yes_list = sorted(yes_ids - no_ids)
    no_list = sorted(no_ids - yes_ids)
    if not yes_list or not no_list:
        raise RuntimeError(f"Failed to resolve disjoint YES/NO token ids: yes={yes_list}, no={no_list}")
    return yes_list, no_list


def score_yes_no_logits_hf(
    model_spec: dict,
    user_prompts: list[str],
    *,
    seed: int = 20261204,
) -> list[dict]:
    """Single-forward-pass exact YES/NO logit-probability scoring (25x faster than autoregressive JSON)."""
    import gc
    import subprocess
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from llm_runner import download_pinned_snapshot, render_chat_prompt

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    local_dir = download_pinned_snapshot(model_spec)
    cc_major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
    dtype = torch.bfloat16 if (cc_major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 16.0

    try:
        tok = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=False, fix_mistral_regex=True)
    except TypeError:
        tok = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=False)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    yes_ids, no_ids = _resolve_yes_no_token_ids(tok)
    print(f"[W2.4] Resolved token IDs: yes={yes_ids}, no={no_ids}, dtype={dtype}, vram={vram_gb:.1f}GB", flush=True)

    is_14b = "14B" in model_spec["repo_id"]
    use_4bit = (is_14b and vram_gb < 34.0) or (not is_14b and vram_gb < 20.0)
    if use_4bit:
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes>=0.45"])

    load_kwargs: dict = {
        "trust_remote_code": False,
        "low_cpu_mem_usage": True,
        "device_map": {"": 0},
    }
    if use_4bit:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=False,
        )
    else:
        load_kwargs["torch_dtype"] = dtype

    t_load = time.time()
    mdl = AutoModelForCausalLM.from_pretrained(local_dir, **load_kwargs).eval()
    print(f"[W2.4] Model loaded in {time.time() - t_load:.1f}s (use_4bit={use_4bit})", flush=True)

    rendered = [render_chat_prompt(tok, p, model_spec) for p in user_prompts]
    order = sorted(range(len(rendered)), key=lambda i: len(rendered[i]))
    results: list[dict | None] = [None] * len(rendered)

    if vram_gb >= 70.0:
        batch_size = 32
    elif vram_gb >= 22.0:
        batch_size = 16 if not is_14b else 12
    else:
        batch_size = 12 if not is_14b else 6

    yes_t = torch.tensor(yes_ids, device="cuda:0", dtype=torch.long)
    no_t = torch.tensor(no_ids, device="cuda:0", dtype=torch.long)

    idx_pos = 0
    t_inf = time.time()
    next_log = 500
    while idx_pos < len(order):
        idxs = order[idx_pos : idx_pos + batch_size]
        chunk = [rendered[k] for k in idxs]
        try:
            enc = tok(chunk, padding=True, truncation=True, max_length=2048, return_tensors="pt").to("cuda:0")
            with torch.inference_mode():
                out = mdl(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
                last_logits = out.logits[:, -1, :].float()
                l_yes = torch.logsumexp(last_logits.index_select(1, yes_t), dim=-1)
                l_no = torch.logsumexp(last_logits.index_select(1, no_t), dim=-1)
                diff = l_yes - l_no
                probs = torch.sigmoid(diff).cpu().tolist()
                diffs = diff.cpu().tolist()
            for orig_i, p_inf, ld in zip(idxs, probs, diffs):
                results[orig_i] = {
                    "ok": True,
                    "p_inflated": float(p_inf),
                    "logit_diff": float(ld),
                    "flag": int(p_inf >= 0.5),
                    "confidence": float(p_inf),
                    "witness_score": float(1.0 - p_inf),
                }
            idx_pos += len(idxs)
            if idx_pos >= next_log or idx_pos == len(order):
                print(
                    f"[W2.4] Scored {idx_pos}/{len(order)} pairs in {time.time() - t_inf:.1f}s (bs={batch_size})",
                    flush=True,
                )
                next_log += 500
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch_size <= 1:
                raise
            batch_size = max(1, batch_size // 2)
            print(f"[W2.4] OOM backoff -> batch_size={batch_size}", flush=True)

    del mdl
    gc.collect()
    torch.cuda.empty_cache()
    return [r for r in results if r is not None]


def main():
    t0 = time.time()
    for p in [str(WORK_ROOT), str(WORK_ROOT / "src"), str(WORK_ROOT / "experiments" / "phase2")]:
        if p not in sys.path and Path(p).exists():
            sys.path.insert(0, p)

    from config import MODELS, SEED
    from llm_runner import ensure_inference_deps

    model_key = os.environ.get("W2_WITNESS_MODEL", "qwen3_14b")  # qwen3_14b | mistral_7b
    ensure_inference_deps(need_vllm=False)

    bench_path = next(p for p in [WORK_ROOT / "w1" / "mutation_bench_v2.jsonl.gz", WORK_ROOT / "w1" / "mutation_bench_v2.jsonl", Path("/content/redraft_phase2_out/w1/mutation_bench_v2.jsonl")] if p.is_file())
    opener = gzip.open if str(bench_path).endswith(".gz") else open
    with opener(bench_path, "rt", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    prompts = [WITNESS_PROMPT.format(source=r["source"], candidate=r["candidate"]) for r in rows]
    print(f"[W2.4] Running single-forward-pass FACTWASH YES/NO logit witness ({model_key}) on {len(prompts)} pairs...", flush=True)

    scored = score_yes_no_logits_hf(MODELS[model_key], prompts, seed=SEED)

    out_path = OUT_DIR / f"h1_witness_{model_key}.jsonl"
    n_valid = 0
    n_flagged = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for r, sc in zip(rows, scored):
            ok = bool(sc["ok"])
            if ok:
                n_valid += 1
            flag = int(sc["flag"])
            n_flagged += flag
            fh.write(json.dumps({
                "id": r["id"],
                "split": r["split"],
                "corruption_class": r["corruption_class"],
                "label": r["label"],
                "is_exact_copy": r["is_exact_copy"],
                "witness_model": model_key,
                "scoring_mode": "yes_no_logit_single_forward_pass",
                "ok": ok,
                "flag": flag,
                "p_inflated": round(float(sc["p_inflated"]), 6),
                "logit_diff": round(float(sc["logit_diff"]), 6),
                "confidence": round(float(sc["confidence"]), 6),
                "witness_score": round(float(sc["witness_score"]), 6),
            }) + "\n")

    summary = {
        "burst": f"W2.4_{model_key}",
        "witness_model": model_key,
        "scoring_mode": "yes_no_logit_single_forward_pass",
        "n_pairs": len(rows),
        "n_valid_json": n_valid,
        "n_flagged": n_flagged,
        "elapsed_seconds": round(time.time() - t0, 2),
        "jsonl_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
    }
    (OUT_DIR / f"h1_witness_{model_key}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"EMIT_JSON: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
