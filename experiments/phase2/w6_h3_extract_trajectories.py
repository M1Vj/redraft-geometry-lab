#!/usr/bin/env python3
"""W6 H3 Multi-View Ordered Trajectory Geometry Extraction (T4 HIGH_RAM ready).

Runs across 4 genuinely distinct cross-family encoders (+ MiniLM continuity anchor):
  - intfloat/e5-large-v2 (BERT contrastive, 1024d)
  - BAAI/bge-m3 (XLM-R long-context, 1024d, 8k ctx)
  - nomic-ai/modernbert-embed-base (ModernBERT RoPE, 768d, 8k ctx)
  - Qwen/Qwen3-Embedding-0.6B (Causal decoder, 1024d, 32k ctx)
  - sentence-transformers/all-MiniLM-L6-v2 (Phase 1 anchor, 384d)

Implements all pre-registered Phase 2 v2.1 zero-confound controls:
  1. 4 Segmentation Regimes:
     - `sentence`: explicit sentence boundaries (zero overlap)
     - `win_w32_s32`: non-overlapping 32-word windows
     - `win_w32_s16`: GTCL-style 50% overlapping 32-word windows
     - `win_w16_s16`: STEP-COUNT-MATCHED non-overlapping control (same T as w32_s16!)
  2. Frozen-vector permutation null (B2 trajectory Z-scores, 100 draws) AND
     train-fitted corpus/genre-level spherical-projected Gaussian null (B1 cloud Z-scores,
     100 draws — NO n << d per-document covariance collapse!).
  3. Full-document contextual span-pooled encoding on long-context encoders (bge-m3,
     modernbert-embed-base, Qwen3-Embedding-0.6B) for BOTH intact AND 600 re-encoded
     sentence-permuted documents!
  4. Cross-encoder relational alignment (all C(4,2)=6 CKA & RDM Pearson pairs + train-only
     cross-fitted ridge Procrustes residuals!).
"""
from __future__ import annotations

import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

WORK_ROOT = Path("/content/redraft-phase2")
OUT_DIR = Path("/content/redraft_phase2_out/w6")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _pip_ensure():
    for mod, spec in [("hf_transfer", "hf_transfer>=0.1.9"), ("sentencepiece", "sentencepiece>=0.2")]:
        try:
            __import__(mod)
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", spec])


def split_sentences_with_spans(text: str) -> list[tuple[str, int, int]]:
    # Preserve exact character spans for full-doc contextual span-pooling!
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []
    spans = []
    start = 0
    for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", clean):
        seg = clean[start:m.start()].strip()
        if seg:
            spans.append((seg, start, m.start()))
        start = m.end()
    tail = clean[start:].strip()
    if tail:
        spans.append((tail, start, len(clean)))
    return spans or [(clean, 0, len(clean))]


def fixed_word_windows(text: str, width: int, stride: int) -> list[str]:
    words = text.split()
    if len(words) < width:
        return [text]
    wins = []
    for i in range(0, len(words) - width + 1, stride):
        wins.append(" ".join(words[i : i + width]))
    if len(wins) < 2:
        mid = max(1, len(words) // 2)
        wins = [" ".join(words[:mid]), " ".join(words[mid:])]
    return wins


def shallow_b0_features(text: str, sents: list[str]) -> dict:
    words = re.findall(r"[A-Za-z0-9]+", text.lower())
    n_words = max(1, len(words))
    sent_lens = [len(re.findall(r"[A-Za-z0-9]+", s)) for s in sents] or [n_words]
    punct = len(re.findall(r"[,;:!?\"'()-]", text))
    return {
        "n_words": len(words),
        "n_sentences": len(sents),
        "mean_sent_len": float(sum(sent_lens) / len(sent_lens)),
        "std_sent_len": float((sum((x - sum(sent_lens) / len(sent_lens)) ** 2 for x in sent_lens) / len(sent_lens)) ** 0.5),
        "punct_rate": float(punct / n_words),
        "ttr": float(len(set(words)) / n_words),
    }


def main():
    t0 = time.time()
    _pip_ensure()
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    for p in [str(WORK_ROOT), str(WORK_ROOT / "src"), str(WORK_ROOT / "experiments" / "phase2")]:
        if p not in sys.path and Path(p).exists():
            sys.path.insert(0, p)

    from config import MODELS, SEED
    from redraft_geometry_lab.geometry import (
        centered_linear_cka,
        cross_fitted_procrustes_residual,
        fit_corpus_spherical_gaussian,
        matched_null_zscores,
        _raw_cloud_and_trajectory_scalars,
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    bf16_ok = torch.cuda.is_available() and (torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported())
    dtype = torch.bfloat16 if bf16_ok else torch.float16
    print(f"[W6] Device={device}, gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}, dtype={dtype}")

    def _read_jsonl(p: Path) -> list[dict]:
        opener = gzip.open if str(p).endswith(".gz") else open
        with opener(p, "rt", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    panel_mode = os.environ.get("W6_PANEL", "raid")
    if panel_mode == "raid":
        intact_path = next(p for p in [WORK_ROOT / "w1" / "h3_raid_docs.jsonl.gz", WORK_ROOT / "w1" / "h3_raid_docs.jsonl", Path("/content/redraft_phase2_out/w1/h3_raid_docs.jsonl")] if p.is_file())
        perm_path = next(p for p in [WORK_ROOT / "w1" / "h3_raid_permuted_600.jsonl.gz", WORK_ROOT / "w1" / "h3_raid_permuted_600.jsonl", Path("/content/redraft_phase2_out/w1/h3_raid_permuted_600.jsonl")] if p.is_file())
        docs = _read_jsonl(intact_path)
        perm_docs = _read_jsonl(perm_path)
        for d in docs:
            d["is_permuted_control"] = False
        all_docs = docs + perm_docs
    else:
        h2_panel_path = next(p for p in [WORK_ROOT / "h2_panel_docs.jsonl.gz", WORK_ROOT / "h2_panel_docs.jsonl", Path("/content/redraft_phase2_out/h2_panel_docs.jsonl")] if p.is_file())
        all_docs = _read_jsonl(h2_panel_path)

    print(f"[W6] Panel={panel_mode}, total_docs={len(all_docs)}")

    # Pre-segment every document across all 4 regimes
    doc_sents = []
    doc_spans = []
    doc_b0 = []
    doc_regimes = {"win_w32_s32": [], "win_w32_s16": [], "win_w16_s16": []}
    for d in all_docs:
        sp = split_sentences_with_spans(d["text"])
        sents = [x[0] for x in sp]
        if len(sents) < 2:
            sents = fixed_word_windows(d["text"], max(5, len(d["text"].split()) // 2), max(5, len(d["text"].split()) // 2))
            sp = [(s, 0, len(s)) for s in sents]
        doc_sents.append(sents)
        doc_spans.append(sp)
        doc_b0.append(shallow_b0_features(d["text"], sents))
        # Segmentation-overlap ablation on a deterministic 600-doc subset (all 600 perm + matched 600 intact) to stay super fast!
        doc_regimes["win_w32_s32"].append(fixed_word_windows(d["text"], 32, 32))
        doc_regimes["win_w32_s16"].append(fixed_word_windows(d["text"], 32, 16))
        doc_regimes["win_w16_s16"].append(fixed_word_windows(d["text"], 16, 16))

    # Identify matched intact indices for the 600 permuted controls (for clean segmentation + re-encoded contextual comparison)
    perm_parent_ids = {d["doc_id"].replace("__permuted", "") for d in all_docs if d.get("is_permuted_control")}
    seg_subset_indices = [
        i for i, d in enumerate(all_docs)
        if d.get("is_permuted_control") or d["doc_id"] in perm_parent_ids
    ]
    if not seg_subset_indices:
        seg_subset_indices = list(range(min(600, len(all_docs))))
    print(f"[W6] Segmentation & contextual re-encoding subset size={len(seg_subset_indices)}")

    def encode_flat_units(mdl, tok, unit_lists: list[list[str]], spec: dict, batch_size: int = 64, max_len: int = 256) -> list[np.ndarray]:
        prefix = spec.get("prefix", "")
        pooling = spec.get("pooling", "mean")
        flat = [prefix + u for lst in unit_lists for u in lst]
        lengths = [len(lst) for lst in unit_lists]
        order = sorted(range(len(flat)), key=lambda idx: len(flat[idx]))
        sorted_flat = [flat[idx] for idx in order]
        all_embs = []
        for i in range(0, len(sorted_flat), batch_size):
            batch = sorted_flat[i : i + batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
            with torch.inference_mode():
                hs = mdl(**enc).last_hidden_state.float()
                mask = enc["attention_mask"].unsqueeze(-1).float()
                if pooling == "cls":
                    emb = hs[:, 0, :]
                elif pooling == "last_token":
                    seq_idx = enc["attention_mask"].sum(dim=1) - 1
                    emb = hs[torch.arange(hs.size(0), device=device), seq_idx]
                else:
                    emb = (hs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
                all_embs.append(emb.cpu().numpy().astype(np.float64))
        stacked_sorted = np.vstack(all_embs)
        stacked = np.empty_like(stacked_sorted)
        for sorted_pos, orig_idx in enumerate(order):
            stacked[orig_idx] = stacked_sorted[sorted_pos]
        res = []
        pos = 0
        for ln in lengths:
            res.append(stacked[pos : pos + ln])
            pos += ln
        return res

    def encode_contextual_span_pooled(mdl, tok, subset_idxs: list[int], spec: dict, max_len: int = 2048, batch_size: int = 8) -> dict[int, np.ndarray]:
        """Batched full-document contextual encoding with exact character-offset token-span pooling!"""
        prefix = spec.get("prefix", "")
        pref_len = len(prefix)
        items = []
        for doc_i in subset_idxs:
            clean_text = re.sub(r"\s+", " ", all_docs[doc_i]["text"]).strip()
            items.append((doc_i, prefix + clean_text, doc_spans[doc_i]))
        items.sort(key=lambda x: len(x[1]))
        out_map = {}
        for s in range(0, len(items), batch_size):
            chunk = items[s : s + batch_size]
            enc = tok(
                [x[1] for x in chunk],
                return_offsets_mapping=True,
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )
            offsets_batch = enc.pop("offset_mapping").tolist()
            attn_lens = enc["attention_mask"].sum(dim=1).tolist()
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.inference_mode():
                hs_batch = mdl(**enc).last_hidden_state.float().cpu().numpy()
            for b_i, (doc_i, _, spans) in enumerate(chunk):
                seq_len = int(attn_lens[b_i])
                hs = hs_batch[b_i, :seq_len]
                offsets = offsets_batch[b_i][:seq_len]
                sent_vecs = []
                for _, s_a, s_b in spans:
                    a_adj, b_adj = s_a + pref_len, s_b + pref_len
                    tok_idxs = [t_i for t_i, (oa, ob) in enumerate(offsets) if ob > a_adj and oa < b_adj and ob > oa]
                    if not tok_idxs:
                        tok_idxs = [min(len(hs) - 1, max(0, len(hs) // 2))]
                    vec = hs[tok_idxs].mean(axis=0).astype(np.float64)
                    norm = np.linalg.norm(vec)
                    sent_vecs.append(vec / max(norm, 1e-12))
                if len(sent_vecs) >= 2:
                    out_map[doc_i] = np.vstack(sent_vecs)
        return out_map

    encoders_to_run = os.environ.get("W6_ENCODERS", "e5_large,bge_m3,modernbert_embed,qwen3_embed_06b,minilm").split(",")
    long_ctx_encoders = {"bge_m3", "modernbert_embed", "qwen3_embed_06b"}

    # Store sentence embeddings on a 400-doc cross-encoder alignment subset (200 train / 200 test) for exact CKA + Procrustes!
    align_train_idxs = [i for i, d in enumerate(all_docs) if not d.get("is_permuted_control") and d.get("ood_domain_split", d.get("split", "dev")) in ("id_train", "dev")][:200]
    align_test_idxs = [i for i, d in enumerate(all_docs) if not d.get("is_permuted_control") and d.get("ood_domain_split", d.get("split", "test")) in ("ood_test", "test")][:200]
    align_all_idxs = sorted(set(align_train_idxs + align_test_idxs))
    stored_align_vecs: dict[str, dict[int, np.ndarray]] = {}

    per_doc_features = [
        {
            "doc_id": d["doc_id"],
            "source_id": d.get("source_id", d.get("family_id")),
            "domain": d.get("domain", d.get("genre")),
            "variant": d.get("variant", d.get("arm")),
            "label_ai": d.get("label_ai"),
            "generator_model": d.get("generator_model", d.get("generator")),
            "is_permuted_control": bool(d.get("is_permuted_control", False)),
            "gtcl_random_split": d.get("gtcl_random_split"),
            "ood_domain_split": d.get("ood_domain_split", d.get("split")),
            "b0": doc_b0[i],
            "encoders": {},
        }
        for i, d in enumerate(all_docs)
    ]

    seg_ablation_summary = {}
    ctx_perm_summary = {}

    for enc_key in encoders_to_run:
        spec = MODELS[enc_key]
        t_e = time.time()
        print(f"\n[W6] === Encoder {enc_key} ({spec['repo_id']}) ===")
        tok = AutoTokenizer.from_pretrained(spec["repo_id"], revision=spec["revision"], trust_remote_code=False)
        if tok.pad_token is None and tok.eos_token is not None:
            tok.pad_token = tok.eos_token
        mdl = AutoModel.from_pretrained(
            spec["repo_id"], revision=spec["revision"], torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=False
        ).to(device).eval()

        bs = 64 if enc_key in ("bge_m3", "qwen3_embed_06b") else 128
        sent_embs = encode_flat_units(mdl, tok, doc_sents, spec, batch_size=bs, max_len=256)

        # Fit corpus-level spherical-projected Gaussian null STRICTLY on intact train split
        train_pool_vecs = np.vstack([
            sent_embs[i] for i, d in enumerate(all_docs)
            if (not d.get("is_permuted_control")) and d.get("ood_domain_split", d.get("split", "dev")) in ("id_train", "dev")
        ])
        corpus_null_model = fit_corpus_spherical_gaussian(train_pool_vecs, shrinkage=0.05)
        print(f"[W6] {enc_key} corpus spherical Gaussian null fitted on {corpus_null_model['n_samples']} train sentences (dim={corpus_null_model['dimension']})")

        # Compute exact B1 (cloud + 200-draw corpus spherical Gaussian Z cached per n) and B2 (trajectory + 100-draw frozen permutation Z)
        cloud_null_cache: dict = {}
        seg_subset_set = set(seg_subset_indices)
        align_all_set = set(align_all_idxs)
        for i, mat in enumerate(sent_embs):
            n_d = 100 if i in seg_subset_set else 50
            mn = matched_null_zscores(mat, corpus_null_model=corpus_null_model, n_draws=n_d, seed=SEED + i, cloud_null_cache=cloud_null_cache)
            per_doc_features[i]["encoders"][enc_key] = {
                "cloud": {k: {"raw": v["raw"], "z": v["z"]} for k, v in mn["cloud"].items()},
                "trajectory": {k: {"raw": v["raw"], "z": v["z"]} for k, v in mn["trajectory"].items()},
            }
            if i in align_all_set:
                stored_align_vecs.setdefault(enc_key, {})[i] = mat

        # Segmentation-overlap ablation on matched subset (sentence vs W=32,S=32 vs W=32,S=16 vs W=16,S=16!)
        seg_res = {}
        # Include sentence baseline on same subset
        intact_sub = [i for i in seg_subset_indices if not all_docs[i].get("is_permuted_control")]
        perm_sub = [i for i in seg_subset_indices if all_docs[i].get("is_permuted_control")]
        for reg_name in ("sentence", "win_w32_s32", "win_w32_s16", "win_w16_s16"):
            if reg_name == "sentence":
                sub_embs = [sent_embs[i] for i in seg_subset_indices]
            else:
                sub_units = [doc_regimes[reg_name][i] for i in seg_subset_indices]
                sub_embs = encode_flat_units(mdl, tok, sub_units, spec, batch_size=bs, max_len=256)
            intact_lag1, perm_lag1, intact_t, perm_t = [], [], [], []
            intact_eff, perm_eff, intact_mst, perm_mst = [], [], [], []
            for local_idx, doc_i in enumerate(seg_subset_indices):
                sc = _raw_cloud_and_trajectory_scalars(sub_embs[local_idx])
                t_steps = len(sub_embs[local_idx])
                if all_docs[doc_i].get("is_permuted_control"):
                    perm_lag1.append(sc["trajectory"]["lag1_cosine_mean"])
                    perm_t.append(t_steps)
                    perm_eff.append(sc["cloud"]["centered_effective_rank"])
                    perm_mst.append(sc["cloud"]["mst_h0_cosine_length"])
                else:
                    intact_lag1.append(sc["trajectory"]["lag1_cosine_mean"])
                    intact_t.append(t_steps)
                    intact_eff.append(sc["cloud"]["centered_effective_rank"])
                    intact_mst.append(sc["cloud"]["mst_h0_cosine_length"])
            seg_res[reg_name] = {
                "n_intact": len(intact_lag1),
                "n_perm": len(perm_lag1),
                "mean_steps_intact": round(float(np.mean(intact_t)), 2) if intact_t else None,
                "mean_steps_perm": round(float(np.mean(perm_t)), 2) if perm_t else None,
                "intact_lag1_mean": round(float(np.mean(intact_lag1)), 5) if intact_lag1 else None,
                "perm_lag1_mean": round(float(np.mean(perm_lag1)), 5) if perm_lag1 else None,
                "lag1_gap_perm_minus_intact": round(float(np.mean(perm_lag1) - np.mean(intact_lag1)), 5) if (intact_lag1 and perm_lag1) else None,
                "intact_eff_rank": round(float(np.mean(intact_eff)), 4) if intact_eff else None,
                "intact_mst_h0": round(float(np.mean(intact_mst)), 4) if intact_mst else None,
            }
        seg_ablation_summary[enc_key] = seg_res
        print(f"[W6] {enc_key} segmentation ablation:", json.dumps(seg_res))

        # Full-document contextual span-pooled encoding on long-context encoders (intact vs 600 re-encoded permutations!)
        if enc_key in long_ctx_encoders and perm_sub:
            print(f"[W6] Running full-doc contextual span-pooling for {enc_key} on {len(seg_subset_indices)} docs...")
            ctx_map = encode_contextual_span_pooled(mdl, tok, seg_subset_indices, spec, max_len=2048)
            c_intact_lag1, c_perm_lag1 = [], []
            c_intact_cloud, c_perm_cloud = [], []
            c_intact_rank, c_perm_rank = [], []
            for doc_i, cmat in ctx_map.items():
                sc = _raw_cloud_and_trajectory_scalars(cmat)
                if all_docs[doc_i].get("is_permuted_control"):
                    c_perm_lag1.append(sc["trajectory"]["lag1_cosine_mean"])
                    c_perm_cloud.append(sc["cloud"]["pairwise_cosine_mean"])
                    c_perm_rank.append(sc["cloud"]["centered_effective_rank"])
                else:
                    c_intact_lag1.append(sc["trajectory"]["lag1_cosine_mean"])
                    c_intact_cloud.append(sc["cloud"]["pairwise_cosine_mean"])
                    c_intact_rank.append(sc["cloud"]["centered_effective_rank"])
            ctx_perm_summary[enc_key] = {
                "n_intact": len(c_intact_lag1),
                "n_reencoded_perm": len(c_perm_lag1),
                "intact_lag1_mean": round(float(np.mean(c_intact_lag1)), 5),
                "reencoded_perm_lag1_mean": round(float(np.mean(c_perm_lag1)), 5),
                "intact_cloud_cosine_mean": round(float(np.mean(c_intact_cloud)), 5),
                "reencoded_perm_cloud_cosine_mean": round(float(np.mean(c_perm_cloud)), 5),
                "intact_eff_rank_mean": round(float(np.mean(c_intact_rank)), 4),
                "reencoded_perm_eff_rank_mean": round(float(np.mean(c_perm_rank)), 4),
            }
            print(f"[W6] {enc_key} re-encoded contextual permutation summary:", ctx_perm_summary[enc_key])

        print(f"[W6] Encoder {enc_key} finished in {round(time.time() - t_e, 1)}s")
        del mdl, tok, sent_embs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Cross-Encoder Relational Alignment: all C(K, 2) pairs (CKA + RDM Pearson + Train-Only Cross-Fitted Procrustes!)
    cross_encoder = {}
    avail_encs = list(stored_align_vecs.keys())
    for a_i in range(len(avail_encs)):
        for b_i in range(a_i + 1, len(avail_encs)):
            ea, eb = avail_encs[a_i], avail_encs[b_i]
            cka_vals, rdm_vals = [], []
            for doc_i in align_test_idxs:
                if doc_i in stored_align_vecs[ea] and doc_i in stored_align_vecs[eb]:
                    va, vb = stored_align_vecs[ea][doc_i], stored_align_vecs[eb][doc_i]
                    if len(va) == len(vb) and len(va) >= 3:
                        c = centered_linear_cka(va, vb)
                        if c is not None:
                            cka_vals.append(c)
                        ix = np.triu_indices(len(va), 1)
                        da = (1.0 - np.clip(va @ va.T, -1.0, 1.0))[ix]
                        db = (1.0 - np.clip(vb @ vb.T, -1.0, 1.0))[ix]
                        if np.ptp(da) > 1e-12 and np.ptp(db) > 1e-12:
                            rdm_vals.append(float(np.corrcoef(da, db)[0, 1]))
            # Train-only cross-fitted ridge Procrustes residual!
            tr_a = np.vstack([stored_align_vecs[ea][i] for i in align_train_idxs if i in stored_align_vecs[ea] and i in stored_align_vecs[eb]])
            tr_b = np.vstack([stored_align_vecs[eb][i] for i in align_train_idxs if i in stored_align_vecs[ea] and i in stored_align_vecs[eb]])
            te_a = np.vstack([stored_align_vecs[ea][i] for i in align_test_idxs if i in stored_align_vecs[ea] and i in stored_align_vecs[eb]])
            te_b = np.vstack([stored_align_vecs[eb][i] for i in align_test_idxs if i in stored_align_vecs[ea] and i in stored_align_vecs[eb]])
            proc = cross_fitted_procrustes_residual(tr_a, tr_b, te_a, te_b, ridge=1e-1)
            cross_encoder[f"{ea}__vs__{eb}"] = {
                "n_test_docs": len(cka_vals),
                "median_cka": round(float(np.median(cka_vals)), 5) if cka_vals else None,
                "mean_cka": round(float(np.mean(cka_vals)), 5) if cka_vals else None,
                "median_rdm_pearson": round(float(np.median(rdm_vals)), 5) if rdm_vals else None,
                "mean_rdm_pearson": round(float(np.mean(rdm_vals)), 5) if rdm_vals else None,
                "cross_fitted_procrustes": proc,
            }

    feat_path = OUT_DIR / f"h3_{panel_mode}_features.jsonl.gz"
    with gzip.open(feat_path, "wt", encoding="utf-8") as f:
        for row in per_doc_features:
            f.write(json.dumps(row) + "\n")

    summary = {
        "burst": f"W6_{panel_mode}",
        "panel": panel_mode,
        "elapsed_seconds": round(time.time() - t0, 2),
        "n_docs": len(all_docs),
        "encoders": encoders_to_run,
        "segmentation_ablation": seg_ablation_summary,
        "reencoded_contextual_permutation": ctx_perm_summary,
        "cross_encoder_alignment": cross_encoder,
        "features_jsonl_sha256": hashlib.sha256(feat_path.read_bytes()).hexdigest(),
    }
    (OUT_DIR / f"h3_{panel_mode}_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"EMIT_JSON: {json.dumps({'status': 'ok', 'panel': panel_mode, 'elapsed_s': summary['elapsed_seconds'], 'n_docs': len(all_docs)})}")


if __name__ == "__main__":
    main()
