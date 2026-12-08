#!/usr/bin/env python3
"""W4.6 H2 Verifier & Discourse-Order Grading across all 2,160 H2 generations (T4 HIGH_RAM ready).

Runs H1's calibrated witness-free Redraft-Verify-v2 (MiniCheck-Flan-T5-Large + DeBERTa-v3-large
+ RoBERTa-large bidirectional worst-claim + deterministic audit) AND sentence-to-claim Kendall's
tau discourse-order adherence (using e5-large-v2 best-matching claim alignment) on all H2 outputs!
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
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

WORK_ROOT = Path("/content/redraft-phase2")
OUT_DIR = Path("/content/redraft_phase2_out/w4_6")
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


def main():
    t0 = time.time()
    import numpy as np
    import torch
    from transformers import AutoModel, AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, AutoTokenizer

    for p in [str(WORK_ROOT), str(WORK_ROOT / "src"), str(WORK_ROOT / "experiments" / "phase2")]:
        if p not in sys.path and Path(p).exists():
            sys.path.insert(0, p)

    from config import MODELS
    from redraft_geometry_lab.ablation import kendall_tau_order

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (torch.cuda.is_available() and (torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported())) else torch.float16

    # Load ledgers + H2 generations + H1 calibrated weights/threshold
    ledgers = {
        r["family_id"]: r
        for r in _read_jsonl(WORK_ROOT / "w3" / "h2_ledgers_merged_120.jsonl")
    }
    h1_meta = json.loads((WORK_ROOT / "w2" / "h1_verifier_audit_base.json").read_text(encoding="utf-8"))
    weights = h1_meta["redraft_verify_v2_witness_free_weights"]
    # Use Dev-calibrated conjunctive hard_min gate (strictly superior at 5% non-copy Dev FPR; also log linear score)
    rv2_thr = float(h1_meta["systems"]["redraft_verify_v2_hard_min"]["threshold"])
    rv2_lin_thr = float(h1_meta["systems"]["redraft_verify_v2_witness_free"]["threshold"])

    gens_by_id = {}
    for p in sorted(list((WORK_ROOT / "w4").glob("w4_gen_*.jsonl")) + list((WORK_ROOT / "w4").glob("w4_gen_*.jsonl.gz"))):
        for rec in _read_jsonl(p):
            gens_by_id[rec["id"]] = rec
    all_gens = [gens_by_id[k] for k in sorted(gens_by_id.keys())]
    shard_idx = int(os.environ.get("W46_SHARD", "0"))
    num_shards = int(os.environ.get("W46_NUM_SHARDS", "1"))
    gens = [g for i, g in enumerate(all_gens) if i % num_shards == shard_idx]
    print(f"[W4.6] Grading {len(gens)}/{len(all_gens)} H2 outputs (shard={shard_idx}/{num_shards}, rv2_threshold={rv2_thr:.4f})...", flush=True)

    n = len(gens)
    fwd_pairs, rev_pairs = [], []
    for i, g in enumerate(gens):
        src = ledgers[g["family_id"]]["source"]
        cand = g["output"]
        if g["is_refusal"]:
            continue
        for cs in split_sentences(cand):
            fwd_pairs.append((i, src, cs))
        for ss in split_sentences(src):
            rev_pairs.append((i, cand, ss))

    # 1. DeBERTa-v3-large + RoBERTa-large bidirectional worst-claim (length-sorted batching)
    def run_nli(mkey: str):
        spec = MODELS[mkey]
        tok = AutoTokenizer.from_pretrained(spec["repo_id"], revision=spec["revision"], trust_remote_code=False)
        mdl = AutoModelForSequenceClassification.from_pretrained(spec["repo_id"], revision=spec["revision"], torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=False).to(device).eval()
        id2l = {int(k): str(v).lower() for k, v in mdl.config.id2label.items()}
        ent_i = next(k for k, v in id2l.items() if "entail" in v)
        con_i = next(k for k, v in id2l.items() if "contradict" in v)

        def score(tups):
            vals = np.ones(n, dtype=np.float64)
            ordered = sorted(tups, key=lambda x: len(x[1]) + len(x[2]))
            for s in range(0, len(ordered), 64):
                ch = ordered[s : s + 64]
                enc = tok([x[1] for x in ch], [x[2] for x in ch], padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
                with torch.inference_mode():
                    pr = torch.softmax(mdl(**enc).logits.float(), dim=-1).cpu().numpy()
                for (idx_p, _, _), row_p in zip(ch, pr):
                    sc = float(row_p[ent_i] * (1.0 - row_p[con_i]))
                    if sc < vals[idx_p]:
                        vals[idx_p] = sc
            return vals

        fmin = score(fwd_pairs)
        rmin = score(rev_pairs)
        del mdl, tok
        gc.collect()
        torch.cuda.empty_cache()
        return fmin, rmin, np.minimum(fmin, rmin)

    deb_f, deb_r, deb_b = run_nli("deberta_nli")
    rob_f, rob_r, rob_b = run_nli("roberta_nli")

    # 2. MiniCheck-Flan-T5-Large bidirectional worst-claim (length-sorted batching)
    mc_spec = MODELS["minicheck"]
    mc_tok = AutoTokenizer.from_pretrained(mc_spec["repo_id"], revision=mc_spec["revision"], trust_remote_code=False)
    mc_mdl = AutoModelForSeq2SeqLM.from_pretrained(mc_spec["repo_id"], revision=mc_spec["revision"], torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=False).to(device).eval()
    yes_id = mc_tok.encode("1", add_special_tokens=False)[0]
    no_id = mc_tok.encode("0", add_special_tokens=False)[0]

    def score_mc(tups):
        vals = np.ones(n, dtype=np.float64)
        ordered = sorted(tups, key=lambda x: len(x[1]) + len(x[2]))
        for s in range(0, len(ordered), 48):
            ch = ordered[s : s + 48]
            prompts = [f"predict: {x[1]}\nclaim: {x[2]}" for x in ch]
            enc = mc_tok(prompts, padding=True, truncation=True, max_length=1024, return_tensors="pt").to(device)
            dec = torch.full((len(ch), 1), mc_mdl.config.decoder_start_token_id, dtype=torch.long, device=device)
            with torch.inference_mode():
                logits = mc_mdl(**enc, decoder_input_ids=dec).logits[:, 0, :]
                probs = torch.softmax(torch.stack([logits[:, no_id], logits[:, yes_id]], dim=-1).float(), dim=-1)[:, 1].cpu().numpy()
            for (idx_p, _, _), sc in zip(ch, probs):
                if sc < vals[idx_p]:
                    vals[idx_p] = float(sc)
        return vals

    mc_f = score_mc(fwd_pairs)
    mc_r = score_mc(rev_pairs)
    mc_b = np.minimum(mc_f, mc_r)
    del mc_mdl, mc_tok
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Discourse-order adherence (Kendall's tau against alternative_order & original_order via batched e5-large-v2)
    e5_spec = MODELS["e5_large"]
    e5_tok = AutoTokenizer.from_pretrained(e5_spec["repo_id"], revision=e5_spec["revision"], trust_remote_code=False)
    e5_mdl = AutoModel.from_pretrained(e5_spec["repo_id"], revision=e5_spec["revision"], torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=False).to(device).eval()

    def emb_e5(texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1024), dtype=np.float32)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out_arr = None
        for s in range(0, len(order), 128):
            idxs = order[s : s + 128]
            batch = ["passage: " + texts[k] for k in idxs]
            enc = e5_tok(batch, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            with torch.inference_mode():
                hs = e5_mdl(**enc).last_hidden_state.float()
                mask = enc["attention_mask"].unsqueeze(-1).float()
                vec = (hs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                vec = torch.nn.functional.normalize(vec, p=2, dim=-1).cpu().numpy()
            if out_arr is None:
                out_arr = np.empty((len(texts), vec.shape[1]), dtype=np.float32)
            for pos, k in enumerate(idxs):
                out_arr[k] = vec[pos]
        return out_arr

    # Pre-encode all claim slot summaries in ONE batched call
    claim_texts_all = []
    claim_slices = {}
    for fid, row in ledgers.items():
        if not row.get("claims"):
            continue
        st = len(claim_texts_all)
        for c in row["claims"]:
            claim_texts_all.append(
                f"{c['slots']['subject']} {c['slots']['relation']} {c['slots']['object']} ({c['slots']['conditions']})"
            )
        claim_slices[fid] = ([c["id"] for c in row["claims"]], st, len(claim_texts_all))
    all_claim_vecs = emb_e5(claim_texts_all)
    fam_claim_embs = {fid: (c_ids, all_claim_vecs[st:en]) for fid, (c_ids, st, en) in claim_slices.items()}

    # Pre-encode all H2 output sentences in ONE batched call
    out_sent_texts = []
    out_sent_slices = []
    for i, g in enumerate(gens):
        if g["is_refusal"]:
            out_sent_slices.append((0, 0))
            continue
        sents = split_sentences(g["output"])
        st = len(out_sent_texts)
        out_sent_texts.extend(sents)
        out_sent_slices.append((st, len(out_sent_texts)))
    all_out_sent_vecs = emb_e5(out_sent_texts)

    shard_tag = "" if num_shards <= 1 else f"_s{shard_idx}of{num_shards}"
    out_path = OUT_DIR / f"w4_6_h2_graded{shard_tag}.jsonl.gz"
    with gzip.open(out_path, "wt", encoding="utf-8") as fh:
        for i, g in enumerate(gens):
            row = ledgers[g["family_id"]]
            det_s = float(g["deterministic_audit"]["deterministic_score"])
            if g["is_refusal"]:
                rv2_score = 0.0
                rv2_lin_score = 0.0
                rv2_pass = False
                tau_alt = None
                tau_orig = None
            else:
                rv2_lin_score = float(
                    weights["minicheck_bidir_worst"] * mc_b[i]
                    + weights["deberta_nli_bidir_worst"] * deb_b[i]
                    + weights["roberta_nli_bidir_worst"] * rob_b[i]
                    + weights["deterministic_checkFacts_cue"] * det_s
                )
                rv2_score = float(min(mc_b[i], deb_b[i]) * (0.5 + 0.5 * det_s))
                rv2_pass = rv2_score >= rv2_thr
                st, en = out_sent_slices[i]
                if (en - st) >= 2 and g["family_id"] in fam_claim_embs:
                    c_ids, c_vecs = fam_claim_embs[g["family_id"]]
                    s_vecs = all_out_sent_vecs[st:en]
                    sim = c_vecs @ s_vecs.T  # (n_claims, n_out_sents)
                    best_pos = np.argmax(sim, axis=1)
                    obs_order = [c_ids[k] for k in np.argsort(best_pos, kind="stable")]
                    tau_alt = kendall_tau_order(row["alternative_order"], obs_order)
                    tau_orig = kendall_tau_order(row["original_order"], obs_order)
                else:
                    tau_alt = tau_orig = None

            fh.write(json.dumps({
                "id": g["id"],
                "family_id": g["family_id"],
                "genre": g["genre"],
                "split": g["split"],
                "is_gold_audit_30": g["is_gold_audit_30"],
                "extractor_model": g["extractor_model"],
                "generator": g["generator"],
                "arm": g["arm"],
                "is_refusal": g["is_refusal"],
                "exact_copy": g["exact_copy"],
                "overlap_4gram": g["overlap_4gram"],
                "overlap_5gram": g["overlap_5gram"],
                "copied_8gram_count": g["copied_8gram_count"],
                "word_seq_similarity": g["word_seq_similarity"],
                "input_tokens": g["input_tokens"],
                "output_tokens": g["output_tokens"],
                "deterministic_audit": g["deterministic_audit"],
                "a5_distractor_intrusion": g["a5_distractor_intrusion"],
                "minicheck_fwd_worst": round(float(mc_f[i]), 5),
                "minicheck_rev_worst": round(float(mc_r[i]), 5),
                "minicheck_bidir_worst": round(float(mc_b[i]), 5),
                "deberta_bidir_worst": round(float(deb_b[i]), 5),
                "roberta_bidir_worst": round(float(rob_b[i]), 5),
                "redraft_verify_v2_wf_score": round(rv2_score, 6),
                "redraft_verify_v2_wf_linear_score": round(rv2_lin_score, 6),
                "redraft_verify_v2_wf_pass": rv2_pass,
                "kendall_tau_alternative": round(tau_alt, 5) if tau_alt is not None else None,
                "kendall_tau_original": round(tau_orig, 5) if tau_orig is not None else None,
            }) + "\n")

    summary = {
        "burst": f"W4.6{shard_tag}",
        "shard": shard_idx,
        "num_shards": num_shards,
        "n_graded": n,
        "rv2_threshold": rv2_thr,
        "elapsed_seconds": round(time.time() - t0, 2),
        "jsonl_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
    }
    (OUT_DIR / f"w4_6_summary{shard_tag}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"EMIT_JSON: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
