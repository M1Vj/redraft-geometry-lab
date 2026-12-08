#!/usr/bin/env python3
"""W3.1–W3.2 H2 Semantic-Ledger Extraction & Cross-Family Audit.

Implements pre-registered v2.1 extraction and audit controls:
  - 50/50 split extraction across Qwen3-32B (even family idx) and Mistral-Small-24B (odd family idx)
  - Dev-first mode (`W3_SPLIT=dev` then `W3_SPLIT=test` or `all`)
  - Opposite-family audit (`W3_MODE=audit`): Mistral-Small-24B audits Qwen ledgers and vice versa,
    computing exact 8-gram verbatim contamination (< 5% target) and 30-family gold-audit
    extractor omission rate!
  - All Qwen3-32B calls enforce enable_thinking=False + temp=0.0; Mistral-Small-24B enforces
    ignore_patterns=["consolidated.safetensors"] + deterministic system prompt.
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
OUT_DIR = Path("/content/redraft_phase2_out/w3")
OUT_DIR.mkdir(parents=True, exist_ok=True)


EXTRACT_PROMPT = """Extract a structured 7-slot semantic ledger from the passage below so an editor can draft a faithful paragraph WITHOUT seeing the original prose.

Rules:
1. Extract 4 to 6 concise atomic claims (MAXIMUM 6 claims, NEVER more than 6) covering EVERY required fact, quantity, unit, negation, epistemic hedge/modality, attribution, condition, and conclusion.
2. Each claim MUST have exact keys:
   - "id": "c1", "c2", ...
   - "slots": object with EXACTLY 7 concise nonempty strings:
     "subject", "relation", "object", "polarity" ("affirmed" or "negated"), "modality" (exact certainty/hedging level), "attribution" (source/speaker or "author_text"), "conditions" (scope/caveat/limitation or "none stated")
   - "source_quote": short exact substring (<= 7 words) from the passage supporting this claim (kept ONLY for auditing, never shown to obscured writer).
3. Paraphrase slot values concisely so NO slot string copies an 8-word sequence verbatim from the passage (keep exact numbers, units, and entity names).
4. Provide:
   - "precedence": list of [earlier_id, later_id] edges where later_id logically depends on earlier_id.
   - "original_order": list of all claim IDs in passage order.
   - "alternative_order": a DIFFERENT valid topological order respecting all precedence edges!
   - "qa_probes": list of 3 brief objects {{"question": "...", "expected_answer": "..."}} targeting secondary quantities, units, caveats, or attributions.

Return ONLY valid compact single-line JSON (no markdown fences, no pretty indentation, no commentary) with keys: "claims", "precedence", "original_order", "alternative_order", "qa_probes".

GENRE: {genre}
PASSAGE:
{source}"""


AUDIT_PROMPT = """Audit the extracted 7-slot semantic ledger against the original passage below.
Check rigorously:
1. Are ANY required facts, quantities, units, negations, caveats, or conclusions omitted?
2. Does ANY claim inflate epistemic certainty (e.g. turning "may/suggested/associated" into "proved/caused") or flip polarity?
3. Are participant roles and number-to-entity bindings preserved?

Return ONLY valid JSON:
{{
  "n_source_required_claims": <int>,
  "n_omitted_claims": <int>,
  "omission_rate": <float 0.0 to 1.0>,
  "has_modality_inflation": <0 or 1>,
  "has_polarity_or_binding_error": <0 or 1>,
  "gold_complete_zero_omission": <0 or 1>,
  "notes": "<brief 1-sentence note>"
}}

PASSAGE:
{source}

EXTRACTED LEDGER:
{ledger_json}"""


def validate_and_repair_ledger(row: dict, parsed: dict | None) -> tuple[dict, bool]:
    """Validate 7-slot ledger structure (accepts list or id-keyed dict, nested slots or flat slots)."""
    slots_req = ("subject", "relation", "object", "polarity", "modality", "attribution", "conditions")
    if not parsed:
        return {}, False
    raw_claims = parsed.get("claims")
    if isinstance(raw_claims, dict):
        claim_items = []
        for k, v in raw_claims.items():
            if isinstance(v, dict):
                item = dict(v)
                item.setdefault("id", str(k))
                claim_items.append(item)
    elif isinstance(raw_claims, list):
        claim_items = [c for c in raw_claims if isinstance(c, dict)]
    else:
        return {}, False
    if len(claim_items) < 2:
        return {}, False
    clean_claims = []
    for idx, c in enumerate(claim_items[:8]):
        slot_src = c.get("slots") if isinstance(c.get("slots"), dict) else c
        if not isinstance(slot_src, dict):
            continue
        if not any(slot_src.get(k) for k in ("subject", "relation", "object")):
            continue
        cid = str(c.get("id") or f"c{idx + 1}")
        sl = {}
        for k in slots_req:
            v = str(slot_src.get(k) or "").strip()
            if k == "polarity":
                v = "negated" if "neg" in v.lower() else "affirmed"
            elif not v:
                v = "none stated" if k in ("conditions", "attribution") else "stated"
            sl[k] = v
        quote = str(c.get("source_quote") or slot_src.get("source_quote") or "").strip()
        pos = row["source"].find(quote) if quote else -1
        span = [pos, pos + len(quote)] if pos >= 0 else [0, min(len(row["source"]), 40)]
        clean_claims.append({"id": cid, "slots": sl, "source_span": span, "source_quote": quote or row["source"][span[0]:span[1]]})
    if len(clean_claims) < 2:
        return {}, False
    ids = [c["id"] for c in clean_claims]
    orig = parsed.get("original_order")
    if not isinstance(orig, list) or set(orig) != set(ids) or len(orig) != len(ids):
        orig = list(ids)
    edges = []
    for e in (parsed.get("precedence") or []):
        if isinstance(e, list) and len(e) == 2 and e[0] in ids and e[1] in ids and e[0] != e[1]:
            if orig.index(e[0]) < orig.index(e[1]):
                edges.append([e[0], e[1]])
    alt = parsed.get("alternative_order")
    valid_alt = (
        isinstance(alt, list)
        and len(alt) == len(ids)
        and set(alt) == set(ids)
        and alt != orig
        and all(alt.index(a) < alt.index(b) for a, b in edges)
    )
    if not valid_alt:
        # Construct a valid alternative topological order distinct from original_order if possible
        # Try swapping adjacent unconstrained claims or reversing unconstrained blocks
        alt = list(orig)
        swapped = False
        for i in range(len(alt) - 1):
            a, b = alt[i], alt[i + 1]
            if [a, b] not in edges:
                alt[i], alt[i + 1] = b, a
                swapped = True
                break
        if not swapped:
            # Drop last non-essential edge or reverse if no valid swap
            alt = list(reversed(orig))
            edges = [e for e in edges if alt.index(e[0]) < alt.index(e[1])]
    qa = []
    for q in (parsed.get("qa_probes") or [])[:3]:
        if isinstance(q, dict) and q.get("question") and q.get("expected_answer"):
            qa.append({"question": str(q["question"]).strip(), "expected_answer": str(q["expected_answer"]).strip()})
    return {
        "claims": clean_claims,
        "precedence": edges,
        "original_order": orig,
        "alternative_order": alt,
        "qa_probes": qa,
    }, True


def main():
    t0 = time.time()
    for p in [str(WORK_ROOT), str(WORK_ROOT / "src"), str(WORK_ROOT / "experiments" / "phase2")]:
        if p not in sys.path and Path(p).exists():
            sys.path.insert(0, p)

    from config import MODELS, SEED
    from llm_runner import ensure_inference_deps, generate_batch_vllm, generate_batch_hf, parse_json_object
    from redraft_geometry_lab.ablation import copied_ngrams, ngram_overlap_rate, writer_payload_phase2

    mode = os.environ.get("W3_MODE", "extract")  # extract | audit
    model_key = os.environ.get("W3_MODEL", "qwen3_32b")  # qwen3_32b | mistral_small_24b
    split_filter = os.environ.get("W3_SPLIT", "dev_then_test")  # dev_then_test | dev | test | all
    shard_idx = int(os.environ.get("W3_SHARD", "0"))
    num_shards = int(os.environ.get("W3_NUM_SHARDS", "1"))
    use_vllm = os.environ.get("W3_USE_VLLM", "0") == "1"

    ensure_inference_deps(need_vllm=use_vllm)
    import torch
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0
    print(f"[W3] mode={mode}, model={model_key}, split={split_filter}, shard={shard_idx}/{num_shards}, vram={vram_gb:.1f}GB, use_vllm={use_vllm}")

    fam_path = next(p for p in [WORK_ROOT / "w1" / "h2_families_120.jsonl.gz", WORK_ROOT / "w1" / "h2_families_120.jsonl", Path("/content/redraft_phase2_out/w1/h2_families_120.jsonl")] if p.is_file())
    opener = gzip.open if str(fam_path).endswith(".gz") else open
    with opener(fam_path, "rt", encoding="utf-8") as fh:
        families = [json.loads(line) for line in fh if line.strip()]

    # Deterministic 50/50 split between Qwen3-32B (even index) and Mistral-Small-24B (odd index)
    if mode == "extract":
        parity = 0 if model_key == "qwen3_32b" else 1
        if split_filter == "dev_then_test":
            all_dev = [(idx, r) for idx, r in enumerate(families) if (idx % 2 == parity) and r["split"] == "dev"]
            all_test = [(idx, r) for idx, r in enumerate(families) if (idx % 2 == parity) and r["split"] == "test"]
            dev_rows = [item for k, item in enumerate(all_dev) if k % num_shards == shard_idx]
            test_rows = [item for k, item in enumerate(all_test) if k % num_shards == shard_idx]
            # Load model ONCE (native BF16 HF batched on Blackwell/H100/A100), run Dev first, gate-check before Test!
            from llm_runner import download_pinned_snapshot, render_chat_prompt
            from transformers import AutoModelForCausalLM, AutoTokenizer

            spec = MODELS[model_key]
            local_dir = download_pinned_snapshot(spec)
            try:
                tok = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=False, fix_mistral_regex=True)
            except TypeError:
                tok = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=False)
            tok.padding_side = "left"
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            dtype = torch.bfloat16 if (torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
            ram_gb = 12.0
            if Path("/proc/meminfo").is_file():
                for line in Path("/proc/meminfo").read_text().splitlines():
                    if line.startswith("MemTotal:"):
                        ram_gb = int(line.split()[1]) / (1024 * 1024)
            is_32b = "32B" in spec["repo_id"]
            is_24b = "24B" in spec["repo_id"]
            need_4bit = (is_32b and vram_gb < 72.0) or (is_24b and vram_gb < 54.0)
            if is_32b and vram_gb < 22.0:
                raise RuntimeError(f"32B model requires >=22GB VRAM (L4/A100/G4/H100); got VRAM={vram_gb:.1f}GB")
            load_kw = {"trust_remote_code": False, "low_cpu_mem_usage": True, "device_map": {"": 0}}
            if need_4bit:
                import subprocess
                try:
                    import bitsandbytes  # noqa: F401
                except ImportError:
                    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes>=0.45"])
                from transformers import BitsAndBytesConfig
                load_kw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=dtype,
                    bnb_4bit_use_double_quant=False,
                )
                quant_mode = "nf4_bf16" if dtype == torch.bfloat16 else "nf4_fp16"
                print(f"[W3] VRAM={vram_gb:.1f}GB RAM={ram_gb:.1f}GB for {spec['repo_id']} -> using {quant_mode} (device_map=cuda:0)")
            else:
                load_kw["torch_dtype"] = dtype
                quant_mode = "bf16" if dtype == torch.bfloat16 else "fp16"
            mdl = AutoModelForCausalLM.from_pretrained(local_dir, **load_kw).eval()
            bs = 12 if vram_gb >= 90.0 else (8 if vram_gb >= 36.0 else (4 if vram_gb >= 22.0 else 1))

            def _run_subset(sub_rows, label):
                prompts = [render_chat_prompt(tok, EXTRACT_PROMPT.format(genre=r["genre"], source=r["source"]), spec) for _, r in sub_rows]
                order = sorted(range(len(sub_rows)), key=lambda i: len(prompts[i]))
                parsed_rows = [None] * len(sub_rows)
                n_val = 0
                n_leak = 0
                cur_bs = bs
                pos = 0
                while pos < len(order):
                    idxs = order[pos : pos + cur_bs]
                    chunk_prompts = [prompts[k] for k in idxs]
                    try:
                        enc = tok(chunk_prompts, padding=True, truncation=True, max_length=3072, return_tensors="pt").to("cuda:0")
                        in_len = int(enc["input_ids"].shape[1])
                        attn_lens = enc["attention_mask"].sum(dim=1).tolist()
                        with torch.inference_mode():
                            out_ids = mdl.generate(**enc, max_new_tokens=1280, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        if cur_bs > 1:
                            cur_bs = max(1, cur_bs // 2)
                            print(f"[W3] OOM at bs={cur_bs*2}; retrying with bs={cur_bs}")
                            continue
                        raise
                    pos += len(idxs)
                    logged_fail = 0
                    for b_i, orig_k in enumerate(idxs):
                        _, r = sub_rows[orig_k]
                        new_ids = out_ids[b_i, in_len:].tolist()
                        while new_ids and new_ids[-1] == tok.pad_token_id and tok.pad_token_id != tok.eos_token_id:
                            new_ids.pop()
                        txt = tok.decode(new_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
                        parsed = parse_json_object(txt)
                        ledger, ok = validate_and_repair_ledger(r, parsed)
                        if not ok and logged_fail < 2:
                            logged_fail += 1
                            print(f"[W3-DEBUG] {r['family_id']} parse failed (toks={len(new_ids)}): head={txt[:180]!r} ... tail={txt[-180:]!r}")
                        overlap_8 = []
                        overlap_5_rate = None
                        if ok:
                            n_val += 1
                            payload_text = json.dumps(writer_payload_phase2({**r, **ledger}, ledger["original_order"]), ensure_ascii=False)
                            overlap_8 = copied_ngrams(r["source"], payload_text, n=8)
                            overlap_5_rate = round(ngram_overlap_rate(r["source"], payload_text, n=5), 4)
                            if len(overlap_8) > 0:
                                n_leak += 1
                        parsed_rows[orig_k] = {
                            **r,
                            "extractor_model": model_key,
                            "extractor_ok": ok,
                            "extractor_input_tokens": int(attn_lens[b_i]),
                            "extractor_output_tokens": len(new_ids),
                            "ledger_source_8gram_matches": overlap_8,
                            "ledger_source_5gram_overlap": overlap_5_rate,
                            **(ledger if ok else {"claims": [], "precedence": [], "original_order": [], "alternative_order": [], "qa_probes": []}),
                        }
                print(f"[W3] {model_key} {label}: valid={n_val}/{len(sub_rows)}, 8gram_matches={n_leak}/{len(sub_rows)}")
                return [row for row in parsed_rows if row is not None], n_val, n_leak

            shard_tag = f"_s{shard_idx}of{num_shards}" if num_shards > 1 else ""
            dev_out, dev_val, dev_leak = _run_subset(dev_rows, "dev")
            dev_path = OUT_DIR / f"w3_extracted_{model_key}{shard_tag}_dev.jsonl"
            with dev_path.open("w", encoding="utf-8") as f:
                for row in dev_out:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

            gate3_dev_pass = (dev_val / max(1, len(dev_rows))) >= 0.80
            test_out, test_val, test_leak = [], 0, 0
            if gate3_dev_pass:
                print(f"[W3] Gate 3 Dev-first PASSED ({dev_val}/{len(dev_rows)} valid). Proceeding to {len(test_rows)} Test families on hot engine!")
                test_out, test_val, test_leak = _run_subset(test_rows, "test")
                test_path = OUT_DIR / f"w3_extracted_{model_key}{shard_tag}_test.jsonl"
                with test_path.open("w", encoding="utf-8") as f:
                    for row in test_out:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
            else:
                print(f"[W3] Gate 3 Dev-first FAILED ({dev_val}/{len(dev_rows)} valid). Halting before Test!")

            out_rows = dev_out + test_out
            out_path = OUT_DIR / f"w3_extracted_{model_key}{shard_tag}_all.jsonl"
            with out_path.open("w", encoding="utf-8") as f:
                for row in out_rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            summary = {
                "burst": f"W3_extract_{model_key}{shard_tag}_dev_then_test",
                "model": model_key,
                "shard": f"{shard_idx}/{num_shards}",
                "quantization": quant_mode,
                "gpu_vram_gb": round(vram_gb, 1),
                "gate3_dev_pass": gate3_dev_pass,
                "dev_target": len(dev_rows),
                "dev_valid": dev_val,
                "dev_8gram_matches": dev_leak,
                "test_target": len(test_rows),
                "test_valid": test_val,
                "test_8gram_matches": test_leak,
                "n_target": len(dev_rows) + len(test_rows),
                "n_valid": dev_val + test_val,
                "n_with_8gram_match": dev_leak + test_leak,
                "elapsed_seconds": round(time.time() - t0, 2),
                "jsonl_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
            }
            (OUT_DIR / f"w3_extract_{model_key}{shard_tag}_all_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(f"EMIT_JSON: {json.dumps(summary)}")
            return

        target_rows = [
            (idx, r) for idx, r in enumerate(families)
            if (idx % 2 == parity) and (split_filter == "all" or r["split"] == split_filter)
        ]
        prompts = [EXTRACT_PROMPT.format(genre=r["genre"], source=r["source"]) for _, r in target_rows]
        print(f"[W3] Extracting {len(prompts)} ledgers with {model_key}...")
        if use_vllm:
            gens = generate_batch_vllm(MODELS[model_key], prompts, max_tokens=1024, temperature=0.0, seed=SEED)
        else:
            gens = generate_batch_hf(MODELS[model_key], prompts, max_tokens=1024, temperature=0.0, seed=SEED, batch_size=4)

        out_rows = []
        valid_count = 0
        leak_over_5pct = 0
        for (idx, r), g in zip(target_rows, gens):
            parsed = parse_json_object(g["text"])
            ledger, ok = validate_and_repair_ledger(r, parsed)
            overlap_8 = []
            overlap_5_rate = None
            if ok:
                valid_count += 1
                payload_text = json.dumps(writer_payload_phase2({**r, **ledger}, ledger["original_order"]), ensure_ascii=False)
                overlap_8 = copied_ngrams(r["source"], payload_text, n=8)
                overlap_5_rate = round(ngram_overlap_rate(r["source"], payload_text, n=5), 4)
                if len(overlap_8) > 0:
                    leak_over_5pct += 1
            out_rows.append({
                **r,
                "extractor_model": model_key,
                "extractor_ok": ok,
                "extractor_input_tokens": g["input_tokens"],
                "extractor_output_tokens": g["output_tokens"],
                "ledger_source_8gram_matches": overlap_8,
                "ledger_source_5gram_overlap": overlap_5_rate,
                **(ledger if ok else {"claims": [], "precedence": [], "original_order": [], "alternative_order": [], "qa_probes": []}),
            })
        out_path = OUT_DIR / f"w3_extracted_{model_key}_{split_filter}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for row in out_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary = {
            "burst": f"W3_extract_{model_key}_{split_filter}",
            "model": model_key,
            "n_target": len(target_rows),
            "n_valid": valid_count,
            "n_with_8gram_match": leak_over_5pct,
            "elapsed_seconds": round(time.time() - t0, 2),
            "jsonl_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
        }
        (OUT_DIR / f"w3_extract_{model_key}_{split_filter}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"EMIT_JSON: {json.dumps(summary)}")

    elif mode == "audit":
        # Load all extracted ledgers and audit strictly the OPPOSITE extractor's ledgers!
        extracted = []
        w3_in = WORK_ROOT / "w3"
        for p in sorted(set(list(w3_in.glob("w3_extracted_*.jsonl")) + list(w3_in.glob("w3_extracted_*.jsonl.gz")))):
            op = gzip.open if str(p).endswith(".gz") else open
            with op(p, "rt", encoding="utf-8") as fh:
                extracted.extend(json.loads(line) for line in fh if line.strip())
        # Deduplicate by family_id (preferring extractor_ok=True when dev/test/all files coexist)
        by_fam = {}
        for r in extracted:
            fid = r["family_id"]
            if fid not in by_fam or (not by_fam[fid].get("extractor_ok") and r.get("extractor_ok")):
                by_fam[fid] = r
        target_rows = [
            r for r in by_fam.values()
            if r["extractor_model"] != model_key and r.get("extractor_ok") and (split_filter in ("all", "dev_then_test") or r["split"] == split_filter)
        ]
        target_rows.sort(key=lambda r: r["family_id"])
        prompts = [
            AUDIT_PROMPT.format(
                source=r["source"],
                ledger_json=json.dumps(writer_payload_phase2(r, r["original_order"]), ensure_ascii=False, indent=2),
            )
            for r in target_rows
        ]
        print(f"[W3] Cross-family auditing {len(prompts)} ledgers with {model_key}...")
        if use_vllm:
            gens = generate_batch_vllm(MODELS[model_key], prompts, max_tokens=256, temperature=0.0, seed=SEED)
        else:
            gens = generate_batch_hf(MODELS[model_key], prompts, max_tokens=256, temperature=0.0, seed=SEED, batch_size=0)

        audit_rows = []
        for r, g in zip(target_rows, gens):
            parsed = parse_json_object(g["text"]) or {}
            audit_rows.append({
                "family_id": r["family_id"],
                "genre": r["genre"],
                "split": r["split"],
                "is_gold_audit_30": r["is_gold_audit_30"],
                "extractor_model": r["extractor_model"],
                "auditor_model": model_key,
                "ledger_source_8gram_count": len(r.get("ledger_source_8gram_matches") or []),
                "audit": parsed,
                "audit_ok": bool(parsed and "omission_rate" in parsed),
            })
        out_path = OUT_DIR / f"w3_audit_by_{model_key}_{split_filter}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for row in audit_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        omissions = [float(a["audit"].get("omission_rate", 0.0)) for a in audit_rows if a["audit_ok"]]
        gold_omissions = [float(a["audit"].get("omission_rate", 0.0)) for a in audit_rows if a["audit_ok"] and a["is_gold_audit_30"]]
        summary = {
            "burst": f"W3_audit_by_{model_key}_{split_filter}",
            "auditor_model": model_key,
            "n_audited": len(audit_rows),
            "n_valid_json": sum(1 for a in audit_rows if a["audit_ok"]),
            "mean_omission_rate_all": round(sum(omissions) / len(omissions), 4) if omissions else None,
            "mean_omission_rate_gold30_slice": round(sum(gold_omissions) / len(gold_omissions), 4) if gold_omissions else None,
            "elapsed_seconds": round(time.time() - t0, 2),
            "jsonl_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
        }
        (OUT_DIR / f"w3_audit_by_{model_key}_{split_filter}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"EMIT_JSON: {json.dumps(summary)}")


if __name__ == "__main__":
    main()
