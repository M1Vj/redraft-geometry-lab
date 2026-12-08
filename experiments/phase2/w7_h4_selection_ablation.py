#!/usr/bin/env python3
"""W7.1–W7.3 H4 Matched Generator-Sampling Budget (K=3) Fidelity-Gated Selection Ablation.

Implements pre-registered Track H4 selection policies and compute accounting:
  - Deterministic 40-family held-out test slice (`is_h4_slice_40`, seed 20261204, 10/genre).
  - Generates K=3 stochastic candidates (T=0.7, seeds 101, 102, 103) for A0 and A4 on
    Qwen3.5-9B and Olmo-3-7B-Instruct.
  - Compares FIVE clean selection policies (adding S1b at 0 extra generation CU!):
      S0:  A0 Greedy (1 call, reused from W4)
      S1:  A0 Best-of-3 by e5-large-v2 cosine (industry anti-pattern)
      S1b: A0 Best-of-3 gated by Redraft-Verify-v2 + unchanged abstention fallback (isolates verifier gate!)
      S2:  A4 Best-of-3 gated by Redraft-Verify-v2 + unchanged abstention fallback (isolates obscured drafting!)
      S3:  A4 Best-of-3 gated by Redraft-Verify-v2 + H3a coherence trajectory tie-breaker (conditional on H3a pass!)
"""
from __future__ import annotations

import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
WORK_ROOT = Path("/content/redraft-phase2")
OUT_DIR = Path("/content/redraft_phase2_out/w7")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _read_jsonl(path: Path) -> list[dict]:
    target = path if path.is_file() else Path(str(path) + ".gz")
    opener = gzip.open if str(target).endswith(".gz") else open
    with opener(target, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text)
    return [p.strip() for p in parts if p.strip()] or [text]


def run_generate():
    t0 = time.time()
    for p in [str(WORK_ROOT), str(WORK_ROOT / "src"), str(WORK_ROOT / "experiments" / "phase2")]:
        if p not in sys.path and Path(p).exists():
            sys.path.insert(0, p)

    from config import MODELS
    from llm_runner import ensure_inference_deps, generate_batch_vllm, generate_multi_seed_hf
    from redraft_geometry_lab.ablation import build_phase2_prompt, deterministic_fact_audit, ngram_overlap_rate, sha256_text

    gen_key = os.environ.get("W7_GENERATOR", "olmo3_7b")  # qwen35_9b | olmo3_7b
    use_vllm = os.environ.get("W7_USE_VLLM", "0") == "1"
    ensure_inference_deps(need_vllm=use_vllm)

    ledgers = _read_jsonl(WORK_ROOT / "w3" / "h2_ledgers_merged_120.jsonl")
    h4_fams = sorted([r for r in ledgers if r.get("is_h4_slice_40") and r.get("extractor_ok")], key=lambda r: r["family_id"])
    print(f"[W7] Generating K=3 samples for {len(h4_fams)} families on {gen_key} (A0 + A4 = {len(h4_fams)*6} calls)...")

    jobs_by_seed: dict[int, list[dict]] = {}
    for seed in (101, 102, 103):
        jobs = []
        for row in h4_fams:
            for arm in ("A0_ordinary_baseline", "A4_obscured_alternative"):
                jobs.append({"row": row, "arm": arm, "seed": seed, "prompt": build_phase2_prompt(row, arm)})
        jobs_by_seed[seed] = jobs

    max_tok = int(os.environ.get("W7_MAX_TOKENS", "360"))
    if use_vllm:
        gens_by_seed = {
            seed: generate_batch_vllm(MODELS[gen_key], [j["prompt"] for j in jobs], max_tokens=max_tok, temperature=0.7, seed=seed)
            for seed, jobs in jobs_by_seed.items()
        }
    else:
        gens_by_seed = generate_multi_seed_hf(
            MODELS[gen_key],
            [(seed, [j["prompt"] for j in jobs]) for seed, jobs in jobs_by_seed.items()],
            max_tokens=max_tok,
            temperature=0.7,
            batch_size=0,
        )

    out_rows = []
    for seed in (101, 102, 103):
        for j, g in zip(jobs_by_seed[seed], gens_by_seed[seed]):
            row = j["row"]
            text = g["text"]
            out_rows.append({
                "id": f"h4__{row['family_id']}__{gen_key}__{j['arm']}__seed{seed}",
                "family_id": row["family_id"],
                "genre": row["genre"],
                "generator": gen_key,
                "arm": j["arm"],
                "seed": seed,
                "output": text,
                "output_sha256": sha256_text(text),
                "input_tokens": g["input_tokens"],
                "output_tokens": g["output_tokens"],
                "is_refusal": "CANNOT_DRAFT" in text or len(text.split()) < 10,
                "overlap_5gram": round(ngram_overlap_rate(row["source"], text, 5), 5),
                "deterministic_audit": deterministic_fact_audit(row["source"], text),
            })

    out_path = OUT_DIR / f"w7_candidates_{gen_key}.jsonl.gz"
    with gzip.open(out_path, "wt", encoding="utf-8") as fh:
        for r in out_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "burst": f"W7_gen_{gen_key}",
        "generator": gen_key,
        "n_candidates": len(out_rows),
        "elapsed_seconds": round(time.time() - t0, 2),
        "jsonl_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
    }
    (OUT_DIR / f"w7_gen_{gen_key}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"EMIT_JSON: {json.dumps(summary)}")


def run_score_and_select():
    t0 = time.time()
    import numpy as np
    import torch
    from transformers import AutoModel, AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, AutoTokenizer

    for p in [str(WORK_ROOT), str(WORK_ROOT / "src"), str(WORK_ROOT / "experiments" / "phase2")]:
        if p not in sys.path and Path(p).exists():
            sys.path.insert(0, p)

    from config import MODELS, SEED
    from redraft_geometry_lab.geometry import matched_null_zscores

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (torch.cuda.is_available() and (torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported())) else torch.float16
    h3a_passed = os.environ.get("W7_H3A_PASSED", "1") == "1"

    ledgers = {r["family_id"]: r for r in _read_jsonl(WORK_ROOT / "w3" / "h2_ledgers_merged_120.jsonl")}
    h1_meta = json.loads((WORK_ROOT / "w2" / "h1_verifier_audit_base.json").read_text(encoding="utf-8"))
    weights = h1_meta["redraft_verify_v2_witness_free_weights"]
    rv2_thr = float(h1_meta["systems"]["redraft_verify_v2_hard_min"]["threshold"])

    cands_by_id = {}
    for p in sorted(list((WORK_ROOT / "w7").glob("w7_candidates_*.jsonl")) + list((WORK_ROOT / "w7").glob("w7_candidates_*.jsonl.gz"))):
        for rec in _read_jsonl(p):
            cands_by_id[rec["id"]] = rec
    cands = [cands_by_id[k] for k in sorted(cands_by_id.keys())]
    print(f"[W7.3] Scoring {len(cands)} H4 candidates (h3a_passed={h3a_passed})...")

    n = len(cands)
    fwd_pairs, rev_pairs = [], []
    for i, c in enumerate(cands):
        src = ledgers[c["family_id"]]["source"]
        if c["is_refusal"]:
            continue
        for cs in split_sentences(c["output"]):
            fwd_pairs.append((i, src, cs))
        for ss in split_sentences(src):
            rev_pairs.append((i, c["output"], ss))

    # Bidirectional DeBERTa + RoBERTa + MiniCheck (length-sorted batching)
    def run_nli(mkey: str):
        spec = MODELS[mkey]
        tok = AutoTokenizer.from_pretrained(spec["repo_id"], revision=spec["revision"], trust_remote_code=False)
        mdl = AutoModelForSequenceClassification.from_pretrained(spec["repo_id"], revision=spec["revision"], torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=False).to(device).eval()
        id2l = {int(k): str(v).lower() for k, v in mdl.config.id2label.items()}
        ent_i = next(k for k, v in id2l.items() if "entail" in v)
        con_i = next(k for k, v in id2l.items() if "contradict" in v)
        def sc(tups):
            vals = np.ones(n, dtype=np.float64)
            ordered = sorted(tups, key=lambda x: len(x[1]) + len(x[2]))
            for s in range(0, len(ordered), 64):
                ch = ordered[s : s + 64]
                enc = tok([x[1] for x in ch], [x[2] for x in ch], padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
                with torch.inference_mode():
                    pr = torch.softmax(mdl(**enc).logits.float(), dim=-1).cpu().numpy()
                for (ip, _, _), rp in zip(ch, pr):
                    v = float(rp[ent_i] * (1.0 - rp[con_i]))
                    if v < vals[ip]:
                        vals[ip] = v
            return vals
        out = np.minimum(sc(fwd_pairs), sc(rev_pairs))
        del mdl, tok
        gc.collect()
        torch.cuda.empty_cache()
        return out

    deb_b = run_nli("deberta_nli")
    rob_b = run_nli("roberta_nli")

    mc_spec = MODELS["minicheck"]
    mc_tok = AutoTokenizer.from_pretrained(mc_spec["repo_id"], revision=mc_spec["revision"], trust_remote_code=False)
    mc_mdl = AutoModelForSeq2SeqLM.from_pretrained(mc_spec["repo_id"], revision=mc_spec["revision"], torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=False).to(device).eval()
    yes_id = mc_tok.encode("1", add_special_tokens=False)[0]
    no_id = mc_tok.encode("0", add_special_tokens=False)[0]
    def sc_mc(tups):
        vals = np.ones(n, dtype=np.float64)
        ordered = sorted(tups, key=lambda x: len(x[1]) + len(x[2]))
        for s in range(0, len(ordered), 48):
            ch = ordered[s : s + 48]
            enc = mc_tok([f"predict: {x[1]}\nclaim: {x[2]}" for x in ch], padding=True, truncation=True, max_length=1024, return_tensors="pt").to(device)
            dec = torch.full((len(ch), 1), mc_mdl.config.decoder_start_token_id, dtype=torch.long, device=device)
            with torch.inference_mode():
                lg = mc_mdl(**enc, decoder_input_ids=dec).logits[:, 0, :]
                pr = torch.softmax(torch.stack([lg[:, no_id], lg[:, yes_id]], dim=-1).float(), dim=-1)[:, 1].cpu().numpy()
            for (ip, _, _), v in zip(ch, pr):
                if v < vals[ip]:
                    vals[ip] = float(v)
        return vals
    mc_b = np.minimum(sc_mc(fwd_pairs), sc_mc(rev_pairs))
    del mc_mdl, mc_tok
    gc.collect()
    torch.cuda.empty_cache()

    # e5-large-v2 doc cosine (for S1) + sentence trajectory lag1 Z-score (for S3 tie-breaker!)
    e5_spec = MODELS["e5_large"]
    e5_tok = AutoTokenizer.from_pretrained(e5_spec["repo_id"], revision=e5_spec["revision"], trust_remote_code=False)
    e5_mdl = AutoModel.from_pretrained(e5_spec["repo_id"], revision=e5_spec["revision"], torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=False).to(device).eval()

    def emb_e5(texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1024), dtype=np.float64)
        order = sorted(range(len(texts)), key=lambda idx: len(texts[idx]))
        out_arr = None
        for s in range(0, len(order), 128):
            idxs = order[s : s + 128]
            enc = e5_tok(["passage: " + texts[k] for k in idxs], padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            with torch.inference_mode():
                hs = e5_mdl(**enc).last_hidden_state.float()
                m = enc["attention_mask"].unsqueeze(-1).float()
                v = torch.nn.functional.normalize((hs * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9), p=2, dim=-1).cpu().numpy().astype(np.float64)
            if out_arr is None:
                out_arr = np.empty((len(texts), v.shape[1]), dtype=np.float64)
            for pos, k in enumerate(idxs):
                out_arr[k] = v[pos]
        return out_arr

    src_map = {fid: ledgers[fid]["source"] for fid in sorted({c["family_id"] for c in cands})}
    src_fids = sorted(src_map.keys())
    src_vecs = dict(zip(src_fids, emb_e5([src_map[f] for f in src_fids])))
    cand_vecs = emb_e5([c["output"] for c in cands])

    # Batch-encode all candidate sentences in ONE pass
    all_sents = []
    sent_slices = []
    for c in cands:
        if c["is_refusal"]:
            sent_slices.append((0, 0))
            continue
        sents = split_sentences(c["output"])
        st = len(all_sents)
        all_sents.extend(sents)
        sent_slices.append((st, len(all_sents)))
    all_sent_vecs = emb_e5(all_sents)

    for i, c in enumerate(cands):
        det_s = float(c["deterministic_audit"]["deterministic_score"])
        rv2 = 0.0 if c["is_refusal"] else float(min(mc_b[i], deb_b[i]) * (0.5 + 0.5 * det_s))
        rv2_lin = 0.0 if c["is_refusal"] else float(
            weights["minicheck_bidir_worst"] * mc_b[i]
            + weights["deberta_nli_bidir_worst"] * deb_b[i]
            + weights["roberta_nli_bidir_worst"] * rob_b[i]
            + weights["deterministic_checkFacts_cue"] * det_s
        )
        cos_sim = float(np.dot(src_vecs[c["family_id"]], cand_vecs[i]))
        # Coherence trajectory score = -lag1_z (lag1_cosine_mean is cosine DISTANCE, so negative z = smoother!)
        st, en = sent_slices[i]
        coh_traj = 0.0
        if (en - st) >= 3 and not c["is_refusal"]:
            sv = all_sent_vecs[st:en]
            mn = matched_null_zscores(sv, corpus_null_model=None, n_draws=50, seed=SEED + i)
            z_lag1 = mn["trajectory"]["lag1_cosine_mean"]["z"]
            coh_traj = float(-z_lag1) if z_lag1 is not None else 0.0
        c["e5_doc_cosine"] = round(cos_sim, 5)
        c["redraft_verify_v2_wf_score"] = round(rv2, 6)
        c["redraft_verify_v2_wf_linear_score"] = round(rv2_lin, 6)
        c["redraft_verify_v2_wf_pass"] = bool(rv2 >= rv2_thr and not c["is_refusal"])
        c["trajectory_coherence_score"] = round(coh_traj, 5)

    # Deterministic selection of S1, S1b, S2, S3 per (family_id, generator)
    grouped = {}
    for c in cands:
        grouped.setdefault((c["family_id"], c["generator"], c["arm"]), []).append(c)

    selected = []
    pairs_keys = sorted({(c["family_id"], c["generator"]) for c in cands})
    for fid, gen in pairs_keys:
        a0_pool = grouped.get((fid, gen, "A0_ordinary_baseline"), [])
        a4_pool = grouped.get((fid, gen, "A4_obscured_alternative"), [])

        # S1: A0 Best-of-3 by e5 cosine (industry anti-pattern)
        s1_pick = max(a0_pool, key=lambda x: x["e5_doc_cosine"])
        selected.append({**s1_pick, "policy": "S1_A0_cosine_bo3", "abstained": False})

        # S1b: A0 Best-of-3 gated by Redraft-Verify-v2 + min(overlap_5gram) ranking + unchanged fallback
        a0_pass = [x for x in a0_pool if x["redraft_verify_v2_wf_pass"]]
        if a0_pass:
            pick = min(a0_pass, key=lambda x: x["overlap_5gram"])
            selected.append({**pick, "policy": "S1b_A0_verify_bo3", "abstained": False})
        else:
            selected.append({"family_id": fid, "generator": gen, "arm": "A0_ordinary_baseline", "policy": "S1b_A0_verify_bo3", "abstained": True, "output": ledgers[fid]["source"], "overlap_5gram": 1.0, "redraft_verify_v2_wf_pass": False})

        # S2: A4 Best-of-3 gated by Redraft-Verify-v2 + lowest 5-gram overlap + unchanged fallback
        a4_pass = [x for x in a4_pool if x["redraft_verify_v2_wf_pass"]]
        if a4_pass:
            pick = min(a4_pass, key=lambda x: x["overlap_5gram"])
            selected.append({**pick, "policy": "S2_A4_verify_bo3", "abstained": False})
        else:
            selected.append({"family_id": fid, "generator": gen, "arm": "A4_obscured_alternative", "policy": "S2_A4_verify_bo3", "abstained": True, "output": ledgers[fid]["source"], "overlap_5gram": 1.0, "redraft_verify_v2_wf_pass": False})

        # S3: Conditional on H3a pass — A4 Best-of-3 gated by Redraft-Verify-v2 + trajectory coherence tie-breaker
        if h3a_passed:
            if a4_pass:
                pick = max(a4_pass, key=lambda x: x["trajectory_coherence_score"])
                selected.append({**pick, "policy": "S3_A4_verify_traj_bo3", "abstained": False})
            else:
                selected.append({"family_id": fid, "generator": gen, "arm": "A4_obscured_alternative", "policy": "S3_A4_verify_traj_bo3", "abstained": True, "output": ledgers[fid]["source"], "overlap_5gram": 1.0, "redraft_verify_v2_wf_pass": False})

    cand_path = OUT_DIR / "w7_3_all_candidates_scored.jsonl.gz"
    with gzip.open(cand_path, "wt", encoding="utf-8") as fh:
        for c in cands:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    sel_path = OUT_DIR / "w7_3_selected_policies.jsonl.gz"
    with gzip.open(sel_path, "wt", encoding="utf-8") as fh:
        for s in selected:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")

    summary = {
        "burst": "W7.3",
        "h3a_passed": h3a_passed,
        "n_candidates": len(cands),
        "n_selected_rows": len(selected),
        "abstention_by_policy": {
            pol: round(sum(1 for x in selected if x["policy"] == pol and x["abstained"]) / max(1, sum(1 for x in selected if x["policy"] == pol)), 4)
            for pol in sorted({x["policy"] for x in selected})
        },
        "elapsed_seconds": round(time.time() - t0, 2),
        "selected_sha256": hashlib.sha256(sel_path.read_bytes()).hexdigest(),
    }
    (OUT_DIR / "w7_3_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"EMIT_JSON: {json.dumps(summary)}")


def main():
    mode = os.environ.get("W7_MODE", "generate")
    if mode == "generate":
        run_generate()
    else:
        run_score_and_select()


if __name__ == "__main__":
    main()
