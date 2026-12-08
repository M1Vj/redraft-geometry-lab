#!/usr/bin/env python3
"""W2.1–W2.3 H1 Verifier & Cosine Blindspot Audit on MUTATION-BENCH-v2 (T4 HIGH_RAM ready).

Evaluates on all ~2,800 MUTATION-BENCH-v2 pairs:
  1. 6 Dense Cosine Encoders: MiniLM-L6-v2, e5-large-v2, bge-m3, modernbert-embed-base,
     Qwen3-Embedding-0.6B, AND Qwen3-Embedding-4B (2560d fp16 scale check).
  2. Deterministic literal/unit/negation/certainty-cue checker (`deterministic_fact_audit`).
  3. Bidirectional atomic-sentence verifiers (Forward source->cand AND Reverse cand->source,
     aggregating BOTH mean and worst-claim min!):
     - MiniCheck-Flan-T5-Large (seq2seq 1/0 token probability)
     - DeBERTa-v3-large-mnli-fever-anli-ling-wanli (0=entailment, 2=contradiction)
     - RoBERTa-large-mnli (2=ENTAILMENT, 0=CONTRADICTION)
  4. Witness-free Redraft-Verify-v2 calibrated strictly on non-identical Dev positives
     (exact copies excluded from 5% FPR threshold).

Writes compact numeric scores (no copyrighted text) + calibrated per-class FNR@5%FPR JSON.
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
OUT_DIR = Path(os.environ.get("W2_MERGE_DIR", "/content/redraft_phase2_out/w2"))
if os.environ.get("W2_PART", "all") != "merge":
    OUT_DIR.mkdir(parents=True, exist_ok=True)


def _pip_ensure():
    for mod, spec in [("hf_transfer", "hf_transfer>=0.1.9"), ("sentencepiece", "sentencepiece>=0.2")]:
        try:
            __import__(mod)
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", spec])


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text)
    out = [p.strip() for p in parts if p.strip()]
    return out or [text]


def merge_w2_parts(work_w2_dir: Path) -> dict:
    """Pure-NumPy local merge of W2 part1 (6 encoders + deberta) and part2 (roberta + minicheck)."""
    import numpy as np
    for p in [str(Path(__file__).resolve().parents[2] / "src"), str(Path(__file__).resolve().parent)]:
        if p not in sys.path and Path(p).exists():
            sys.path.insert(0, p)
    from redraft_geometry_lab.evaluation import per_class_fnr_at_fpr

    p1_path = work_w2_dir / "w2_part1_scores.jsonl.gz"
    p2_path = work_w2_dir / "w2_part2_scores.jsonl.gz"
    with gzip.open(p1_path, "rt", encoding="utf-8") as fh:
        r1 = [json.loads(line) for line in fh if line.strip()]
    with gzip.open(p2_path, "rt", encoding="utf-8") as fh:
        r2_by_id = {row["id"]: row for row in (json.loads(line) for line in fh if line.strip())}

    m1 = json.loads((work_w2_dir / "w2_part1_meta.json").read_text(encoding="utf-8"))
    m2 = json.loads((work_w2_dir / "w2_part2_meta.json").read_text(encoding="utf-8"))

    rows = []
    score_keys = sorted(set(r1[0]["scores"].keys()) | set(r2_by_id[r1[0]["id"]]["scores"].keys()))
    scores: dict[str, list[float]] = {k: [] for k in score_keys}
    for row in r1:
        merged_scores = dict(row["scores"])
        merged_scores.update(r2_by_id[row["id"]]["scores"])
        row_copy = dict(row)
        row_copy["scores"] = merged_scores
        rows.append(row_copy)
        for k in score_keys:
            scores[k].append(float(merged_scores[k]))

    n_pairs = len(rows)
    dev_mask = np.array([r["split"] == "dev" for r in rows], dtype=bool)
    test_mask = ~dev_mask
    labels = np.array([int(r["label"]) for r in rows], dtype=np.int64)
    is_exact = np.array([bool(r["is_exact_copy"]) for r in rows], dtype=bool)
    classes = [r["corruption_class"] for r in rows]

    mc_b = np.array(scores["minicheck_bidir_worst"], dtype=np.float64)
    deb_b = np.array(scores["deberta_nli_bidir_worst"], dtype=np.float64)
    rob_b = np.array(scores["roberta_nli_bidir_worst"], dtype=np.float64)
    det_a = np.array(scores["deterministic_checkFacts_cue"], dtype=np.float64)

    best_obj = -1.0
    best_weights = (0.45, 0.35, 0.05, 0.15)
    for w_mc in (0.30, 0.40, 0.50, 0.60):
        for w_deb in (0.20, 0.30, 0.40):
            for w_rob in (0.00, 0.05, 0.10):
                for w_det in (0.10, 0.15, 0.25):
                    s = w_mc + w_deb + w_rob + w_det
                    wm, wd, wr, wt = w_mc / s, w_deb / s, w_rob / s, w_det / s
                    comp = wm * mc_b + wd * deb_b + wr * rob_b + wt * det_a
                    dev_pos = comp[dev_mask & (labels == 1) & (~is_exact)]
                    thr = float(np.quantile(dev_pos, 0.05, method="lower"))
                    dev_neg_recall = float(np.mean(comp[dev_mask & (labels == 0)] < thr))
                    if dev_neg_recall > best_obj:
                        best_obj = dev_neg_recall
                        best_weights = (round(wm, 4), round(wd, 4), round(wr, 4), round(wt, 4))

    wm, wd, wr, wt = best_weights
    rv2_wf = wm * mc_b + wd * deb_b + wr * rob_b + wt * det_a
    scores["redraft_verify_v2_witness_free"] = [float(x) for x in rv2_wf]
    scores["redraft_verify_v2_hard_min"] = [float(min(m, d) * (0.5 + 0.5 * t)) for m, d, t in zip(mc_b, deb_b, det_a)]

    eval_table = {}
    for sys_name, vals in scores.items():
        arr = np.array(vals, dtype=np.float64)
        eval_table[sys_name] = per_class_fnr_at_fpr(
            dev_scores=arr[dev_mask],
            dev_labels=labels[dev_mask],
            test_scores=arr[test_mask],
            test_labels=labels[test_mask],
            test_classes=[c for c, m in zip(classes, test_mask) if m],
            target_fpr=0.05,
            dev_is_exact_copy=is_exact[dev_mask],
            diagnostic_only_fnr_threshold=0.25,
        )

    pair_out = work_w2_dir / "h1_pair_scores.jsonl.gz"
    with gzip.open(pair_out, "wt", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            r["scores"]["redraft_verify_v2_witness_free"] = round(scores["redraft_verify_v2_witness_free"][i], 6)
            r["scores"]["redraft_verify_v2_hard_min"] = round(scores["redraft_verify_v2_hard_min"][i], 6)
            f.write(json.dumps(r) + "\n")

    summary = {
        "burst": "W2.1-W2.3 (merged part1+part2)",
        "elapsed_seconds": round(float(m1.get("elapsed_seconds", 0.0)) + float(m2.get("elapsed_seconds", 0.0)), 2),
        "n_pairs": n_pairs,
        "dev_count": int(dev_mask.sum()),
        "test_count": int(test_mask.sum()),
        "dev_noncopy_positives": int((dev_mask & (labels == 1) & (~is_exact)).sum()),
        "encoder_runtime": m1.get("encoder_runtime", {}),
        "redraft_verify_v2_witness_free_weights": {
            "minicheck_bidir_worst": wm,
            "deberta_nli_bidir_worst": wd,
            "roberta_nli_bidir_worst": wr,
            "deterministic_checkFacts_cue": wt,
            "dev_tuned_recall_at_5fpr": round(best_obj, 5),
        },
        "pair_scores_sha256": hashlib.sha256(pair_out.read_bytes()).hexdigest(),
        "systems": eval_table,
    }
    summary_path = work_w2_dir / "h1_verifier_audit_base.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("\n=== H1 FROZEN TEST SUMMARY (5% Non-Copy Dev FPR) ===")
    for k, v in eval_table.items():
        print(f"  {k:34s} | AUROC={v['test_overall_auroc']:.4f} | FNR={v['test_overall_fnr']:.4f} | TestFPR={v['test_realized_fpr']:.4f}")
    return summary


def main():
    w2_part = os.environ.get("W2_PART", "all")  # all | part1 | part2 | merge
    if w2_part == "merge":
        merge_dir = Path(os.environ.get("W2_MERGE_DIR", str(OUT_DIR)))
        merge_w2_parts(merge_dir)
        return

    t0 = time.time()
    _pip_ensure()
    import numpy as np
    import torch
    from transformers import AutoModel, AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, AutoTokenizer

    for p in [str(WORK_ROOT), str(WORK_ROOT / "src"), str(WORK_ROOT / "experiments" / "phase2")]:
        if p not in sys.path and Path(p).exists():
            sys.path.insert(0, p)

    from config import MODELS
    from redraft_geometry_lab.ablation import deterministic_fact_audit, ngram_overlap_rate, word_sequence_similarity
    from redraft_geometry_lab.evaluation import per_class_fnr_at_fpr

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    bf16_ok = torch.cuda.is_available() and (torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported())
    dtype = torch.bfloat16 if bf16_ok else torch.float16
    print(f"[W2] part={w2_part}, Device={device}, gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}, dtype={dtype}")

    # Load MUTATION-BENCH-v2 (supports .jsonl or .jsonl.gz for fast <2s Colab sync)
    bench_candidates = [
        WORK_ROOT / "w1" / "mutation_bench_v2.jsonl.gz",
        WORK_ROOT / "w1" / "mutation_bench_v2.jsonl",
        Path("/content/redraft_phase2_out/w1/mutation_bench_v2.jsonl"),
        WORK_ROOT / "mutation_bench_v2.jsonl",
    ]
    bench_path = next((p for p in bench_candidates if p.is_file()), None)
    assert bench_path is not None, f"mutation_bench_v2.jsonl(.gz) not found in {bench_candidates}"
    opener = gzip.open if str(bench_path).endswith(".gz") else open
    with opener(bench_path, "rt", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    print(f"[W2] Loaded {len(rows)} pairs from {bench_path}")

    n_pairs = len(rows)
    scores: dict[str, list[float]] = {}

    # 1. Deterministic literal/unit/negation/certainty checker
    det_scores = []
    det_details = []
    for r in rows:
        aud = deterministic_fact_audit(r["source"], r["candidate"])
        det_scores.append(aud["deterministic_score"])
        det_details.append({
            "det_score": aud["deterministic_score"],
            "missing_nums": len(aud["missing_numbers"]),
            "added_nums": len(aud["added_numbers"]),
            "missing_units": len(aud["missing_units"]),
            "pp_drift": int(aud["pp_to_percent_drift"]),
            "neg_mismatch": int(aud["negation_mismatch"]),
            "cert_cue": int(aud["certainty_inflation_cue"]),
            "attr_drop": int(aud["attribution_drop_cue"]),
            "overlap_5gram": round(ngram_overlap_rate(r["source"], r["candidate"], 5), 4),
            "word_seq_sim": round(word_sequence_similarity(r["source"], r["candidate"]), 4),
        })
    scores["deterministic_checkFacts_cue"] = det_scores
    print("[W2] Deterministic audit complete.")

    # 2. Dense Cosine Blindspot Sweep across ALL 6 encoders (including 4B scale check!)
    def encode_texts(model, tok, texts: list[str], spec: dict, batch_size: int = 32, max_len: int = 512) -> np.ndarray:
        prefix = spec.get("prefix", "")
        pooling = spec.get("pooling", "mean")
        # Sort by text length to eliminate wasted padding (exact inverse permutation restored)
        order = sorted(range(len(texts)), key=lambda idx: len(texts[idx]))
        sorted_texts = [texts[idx] for idx in order]
        vecs = []
        for i in range(0, len(sorted_texts), batch_size):
            batch = [prefix + t for t in sorted_texts[i : i + batch_size]]
            enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
            with torch.inference_mode():
                out = model(**enc)
                hs = out.last_hidden_state.float()
                mask = enc["attention_mask"].unsqueeze(-1).float()
                if pooling == "cls":
                    emb = hs[:, 0, :]
                elif pooling == "last_token":
                    seq_idx = enc["attention_mask"].sum(dim=1) - 1
                    emb = hs[torch.arange(hs.size(0), device=device), seq_idx]
                else:
                    emb = (hs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
                vecs.append(emb.cpu().numpy().astype(np.float64))
        stacked = np.vstack(vecs)
        restored = np.empty_like(stacked)
        for sorted_pos, orig_idx in enumerate(order):
            restored[orig_idx] = stacked[sorted_pos]
        return restored

    # Deduplicate unique texts to speed up encoding 2x!
    unique_texts = sorted({r["source"] for r in rows} | {r["candidate"] for r in rows})
    text_to_idx = {t: i for i, t in enumerate(unique_texts)}
    src_idx = np.array([text_to_idx[r["source"]] for r in rows], dtype=np.int64)
    cand_idx = np.array([text_to_idx[r["candidate"]] for r in rows], dtype=np.int64)

    encoder_keys = ["minilm", "e5_large", "bge_m3", "modernbert_embed", "qwen3_embed_06b", "qwen3_embed_4b"]
    encoder_runtime = {}
    if w2_part in ("all", "part1"):
        for enc_key in encoder_keys:
            spec = MODELS[enc_key]
            t_enc = time.time()
            print(f"[W2] Running cosine blindspot sweep for {enc_key} ({spec['repo_id']})...")
            try:
                tok = AutoTokenizer.from_pretrained(spec["repo_id"], revision=spec["revision"], trust_remote_code=False)
                if tok.pad_token is None and tok.eos_token is not None:
                    tok.pad_token = tok.eos_token
                bs = 4 if enc_key == "qwen3_embed_4b" else (16 if enc_key in ("bge_m3", "qwen3_embed_06b") else 48)
                mdl = AutoModel.from_pretrained(
                    spec["repo_id"], revision=spec["revision"], torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=False
                ).to(device).eval()
                embs = encode_texts(mdl, tok, unique_texts, spec, batch_size=bs, max_len=512)
                cos_sims = np.sum(embs[src_idx] * embs[cand_idx], axis=1)
                scores[f"cosine_{enc_key}"] = [float(x) for x in cos_sims]
                peak_gb = round(torch.cuda.max_memory_allocated(0) / 1e9, 2) if torch.cuda.is_available() else 0.0
                encoder_runtime[enc_key] = {"ok": True, "seconds": round(time.time() - t_enc, 1), "peak_vram_gb": peak_gb}
                print(f"[W2] {enc_key} done in {encoder_runtime[enc_key]['seconds']}s (peak VRAM {peak_gb} GB)")
                del mdl, tok, embs
            except Exception as exc:
                encoder_runtime[enc_key] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                print(f"[W2] WARNING: {enc_key} failed: {exc}")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(0)

    # 3. Bidirectional Verifiers: Forward (doc -> cand) & Reverse (cand -> doc)
    # Build sentence-level bidirectional claim lists for worst-claim min aggregation
    fwd_pairs = []  # (pair_idx, premise=source, hypothesis=cand_sent)
    rev_pairs = []  # (pair_idx, premise=candidate, hypothesis=src_sent)
    for i, r in enumerate(rows):
        cand_sents = split_sentences(r["candidate"])
        src_sents = split_sentences(r["source"])
        for cs in cand_sents:
            fwd_pairs.append((i, r["source"], cs))
        # For WikiBio natural stratum where source is long biography and candidate is 1 sentence,
        # reverse coverage only applies to full-passage rewrites (not single-sentence WikiBio probes!)
        if r["stratum"] == "natural_wikibio":
            rev_pairs.append((i, r["source"], r["candidate"]))
        else:
            for ss in src_sents:
                rev_pairs.append((i, r["candidate"], ss))
    print(f"[W2] Sentence-level bidirectional pairs: fwd={len(fwd_pairs)}, rev={len(rev_pairs)}")

    # 3a. NLI classifiers (DeBERTa-v3-large & RoBERTa-large) — both doc-level one-way AND bidirectional worst-claim!
    def run_nli_verifier(model_key: str, batch_size: int = 48):
        spec = MODELS[model_key]
        t_nli = time.time()
        print(f"[W2] Running NLI verifier {model_key}...")
        tok = AutoTokenizer.from_pretrained(spec["repo_id"], revision=spec["revision"], trust_remote_code=False)
        mdl = AutoModelForSequenceClassification.from_pretrained(
            spec["repo_id"], revision=spec["revision"], torch_dtype=dtype, trust_remote_code=False
        ).to(device).eval()
        id2label = {int(k): str(v).lower() for k, v in mdl.config.id2label.items()}
        ent_idx = next(k for k, v in id2label.items() if "entail" in v)
        con_idx = next(k for k, v in id2label.items() if "contradict" in v)
        assert ent_idx == spec["expected_entailment_idx"], f"{model_key} ent_idx mismatch: {id2label}"
        assert con_idx == spec["expected_contradiction_idx"], f"{model_key} con_idx mismatch: {id2label}"

        def score_list(pair_tuples: list[tuple[int, str, str]]) -> tuple[np.ndarray, np.ndarray]:
            p_ent = np.zeros(len(pair_tuples), dtype=np.float64)
            p_con = np.zeros(len(pair_tuples), dtype=np.float64)
            order = sorted(range(len(pair_tuples)), key=lambda idx: len(pair_tuples[idx][1]) + len(pair_tuples[idx][2]))
            for s in range(0, len(order), batch_size):
                idxs = order[s : s + batch_size]
                prems = [pair_tuples[k][1] for k in idxs]
                hyps = [pair_tuples[k][2] for k in idxs]
                enc = tok(prems, hyps, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
                with torch.inference_mode():
                    probs = torch.softmax(mdl(**enc).logits.float(), dim=-1).cpu().numpy()
                for local_i, orig_k in enumerate(idxs):
                    p_ent[orig_k] = probs[local_i, ent_idx]
                    p_con[orig_k] = probs[local_i, con_idx]
            return p_ent, p_con

        # Doc-level one-way (source -> candidate)
        doc_tuples = [(i, r["source"], r["candidate"]) for i, r in enumerate(rows)]
        doc_ent, doc_con = score_list(doc_tuples)
        # Bidirectional sentence-level
        fwd_ent, fwd_con = score_list(fwd_pairs)
        rev_ent, rev_con = score_list(rev_pairs)

        # Aggregate per pair: worst-claim min(p_ent) & max(p_con) -> support_score = p_ent * (1 - p_con)
        fwd_min = np.ones(n_pairs, dtype=np.float64)
        fwd_mean_acc = [[] for _ in range(n_pairs)]
        for (idx_p, _, _), pe, pc in zip(fwd_pairs, fwd_ent, fwd_con):
            sc = float(pe * (1.0 - pc))
            if sc < fwd_min[idx_p]:
                fwd_min[idx_p] = sc
            fwd_mean_acc[idx_p].append(sc)

        rev_min = np.ones(n_pairs, dtype=np.float64)
        for (idx_p, _, _), pe, pc in zip(rev_pairs, rev_ent, rev_con):
            sc = float(pe * (1.0 - pc))
            if sc < rev_min[idx_p]:
                rev_min[idx_p] = sc

        scores[f"{model_key}_doc_oneway"] = [float(pe * (1.0 - pc)) for pe, pc in zip(doc_ent, doc_con)]
        scores[f"{model_key}_fwd_worst"] = [float(x) for x in fwd_min]
        scores[f"{model_key}_rev_worst"] = [float(x) for x in rev_min]
        scores[f"{model_key}_bidir_worst"] = [float(min(f, rv)) for f, rv in zip(fwd_min, rev_min)]
        scores[f"{model_key}_fwd_mean"] = [float(np.mean(xs)) for xs in fwd_mean_acc]
        print(f"[W2] {model_key} done in {round(time.time() - t_nli, 1)}s")
        del mdl, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if w2_part in ("all", "part1"):
        run_nli_verifier("deberta_nli", batch_size=48)
    if w2_part == "part1":
        p1_out = OUT_DIR / "w2_part1_scores.jsonl.gz"
        with gzip.open(p1_out, "wt", encoding="utf-8") as f:
            for i, r in enumerate(rows):
                rec = {
                    "id": r["id"], "source_family": r["source_family"], "genre": r["genre"],
                    "corruption_class": r["corruption_class"], "stratum": r["stratum"],
                    "label": r["label"], "is_exact_copy": r["is_exact_copy"], "split": r["split"],
                    "token_change_fraction": r["token_change_fraction"], **det_details[i],
                    "scores": {k: round(v[i], 6) for k, v in scores.items()},
                }
                f.write(json.dumps(rec) + "\n")
        meta = {"part": "part1", "elapsed_seconds": round(time.time() - t0, 2), "n_pairs": n_pairs, "encoder_runtime": encoder_runtime, "sha256": hashlib.sha256(p1_out.read_bytes()).hexdigest()}
        (OUT_DIR / "w2_part1_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(f"EMIT_JSON: {json.dumps(meta)}")
        return

    if w2_part in ("all", "part2"):
        run_nli_verifier("roberta_nli", batch_size=48)

    # 3b. MiniCheck-Flan-T5-Large (seq2seq 1/0 token probability, doc one-way + bidirectional worst-claim!)
    t_mc = time.time()
    mc_spec = MODELS["minicheck"]
    print("[W2] Running MiniCheck-Flan-T5-Large (doc one-way + bidirectional worst-claim)...")
    mc_tok = AutoTokenizer.from_pretrained(mc_spec["repo_id"], revision=mc_spec["revision"], trust_remote_code=False)
    mc_mdl = AutoModelForSeq2SeqLM.from_pretrained(
        mc_spec["repo_id"], revision=mc_spec["revision"], torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=False
    ).to(device).eval()
    yes_id = mc_tok.encode("1", add_special_tokens=False)[0]
    no_id = mc_tok.encode("0", add_special_tokens=False)[0]

    def score_minicheck(pair_tuples: list[tuple[int, str, str]], batch_size: int = 32) -> np.ndarray:
        out = np.zeros(len(pair_tuples), dtype=np.float64)
        order = sorted(range(len(pair_tuples)), key=lambda idx: len(pair_tuples[idx][1]) + len(pair_tuples[idx][2]))
        for s in range(0, len(order), batch_size):
            idxs = order[s : s + batch_size]
            prompts = [f"predict: {pair_tuples[k][1]}\nclaim: {pair_tuples[k][2]}" for k in idxs]
            enc = mc_tok(prompts, padding=True, truncation=True, max_length=1024, return_tensors="pt").to(device)
            dec = torch.full((len(idxs), 1), mc_mdl.config.decoder_start_token_id, dtype=torch.long, device=device)
            with torch.inference_mode():
                logits = mc_mdl(**enc, decoder_input_ids=dec).logits[:, 0, :]
                two = torch.stack([logits[:, no_id], logits[:, yes_id]], dim=-1).float()
                probs = torch.softmax(two, dim=-1)[:, 1].cpu().numpy()
            for local_i, orig_k in enumerate(idxs):
                out[orig_k] = probs[local_i]
        return out

    mc_doc = score_minicheck([(i, r["source"], r["candidate"]) for i, r in enumerate(rows)], batch_size=32)
    mc_fwd = score_minicheck(fwd_pairs, batch_size=32)
    mc_rev = score_minicheck(rev_pairs, batch_size=32)

    mc_fwd_min = np.ones(n_pairs, dtype=np.float64)
    for (idx_p, _, _), sc in zip(fwd_pairs, mc_fwd):
        if sc < mc_fwd_min[idx_p]:
            mc_fwd_min[idx_p] = float(sc)
    mc_rev_min = np.ones(n_pairs, dtype=np.float64)
    for (idx_p, _, _), sc in zip(rev_pairs, mc_rev):
        if sc < mc_rev_min[idx_p]:
            mc_rev_min[idx_p] = float(sc)

    scores["minicheck_doc_oneway"] = [float(x) for x in mc_doc]
    scores["minicheck_fwd_worst"] = [float(x) for x in mc_fwd_min]
    scores["minicheck_rev_worst"] = [float(x) for x in mc_rev_min]
    scores["minicheck_bidir_worst"] = [float(min(f, rv)) for f, rv in zip(mc_fwd_min, mc_rev_min)]
    print(f"[W2] MiniCheck-Flan-T5-Large done in {round(time.time() - t_mc, 1)}s")
    del mc_mdl, mc_tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if w2_part == "part2":
        p2_out = OUT_DIR / "w2_part2_scores.jsonl.gz"
        with gzip.open(p2_out, "wt", encoding="utf-8") as f:
            for i, r in enumerate(rows):
                rec = {"id": r["id"], "scores": {k: round(v[i], 6) for k, v in scores.items() if k != "deterministic_checkFacts_cue"}}
                f.write(json.dumps(rec) + "\n")
        meta = {"part": "part2", "elapsed_seconds": round(time.time() - t0, 2), "n_pairs": n_pairs, "sha256": hashlib.sha256(p2_out.read_bytes()).hexdigest()}
        (OUT_DIR / "w2_part2_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(f"EMIT_JSON: {json.dumps(meta)}")
        return

    # 4. Fit Witness-Free Redraft-Verify-v2 strictly on Dev split (grid-search simple interpretable weights on Dev)
    dev_mask = np.array([r["split"] == "dev" for r in rows], dtype=bool)
    test_mask = ~dev_mask
    labels = np.array([int(r["label"]) for r in rows], dtype=np.int64)
    is_exact = np.array([bool(r["is_exact_copy"]) for r in rows], dtype=bool)
    classes = [r["corruption_class"] for r in rows]

    mc_b = np.array(scores["minicheck_bidir_worst"], dtype=np.float64)
    deb_b = np.array(scores["deberta_nli_bidir_worst"], dtype=np.float64)
    rob_b = np.array(scores["roberta_nli_bidir_worst"], dtype=np.float64)
    det_a = np.array(scores["deterministic_checkFacts_cue"], dtype=np.float64)

    # Search convex weights on Dev ONLY maximizing worst-class + mean recall at 5% non-copy Dev FPR
    best_obj = -1.0
    best_weights = (0.45, 0.35, 0.05, 0.15)
    for w_mc in (0.30, 0.40, 0.50, 0.60):
        for w_deb in (0.20, 0.30, 0.40):
            for w_rob in (0.00, 0.05, 0.10):
                for w_det in (0.10, 0.15, 0.25):
                    s = w_mc + w_deb + w_rob + w_det
                    wm, wd, wr, wt = w_mc / s, w_deb / s, w_rob / s, w_det / s
                    # Geometric/min-aware hybrid: weighted linear minus hard deterministic penalty
                    comp = wm * mc_b + wd * deb_b + wr * rob_b + wt * det_a
                    dev_pos = comp[dev_mask & (labels == 1) & (~is_exact)]
                    thr = float(np.quantile(dev_pos, 0.05, method="lower"))
                    dev_neg_recall = float(np.mean(comp[dev_mask & (labels == 0)] < thr))
                    if dev_neg_recall > best_obj:
                        best_obj = dev_neg_recall
                        best_weights = (round(wm, 4), round(wd, 4), round(wr, 4), round(wt, 4))

    wm, wd, wr, wt = best_weights
    rv2_wf = wm * mc_b + wd * deb_b + wr * rob_b + wt * det_a
    scores["redraft_verify_v2_witness_free"] = [float(x) for x in rv2_wf]
    # Also test hard-AND conservative min gate: min(minicheck, deberta) * deterministic_penalty
    scores["redraft_verify_v2_hard_min"] = [float(min(m, d) * (0.5 + 0.5 * t)) for m, d, t in zip(mc_b, deb_b, det_a)]

    # 5. Evaluate ALL systems strictly via per_class_fnr_at_fpr (excluding exact copies from Dev 5% FPR!)
    eval_table = {}
    for sys_name, vals in scores.items():
        arr = np.array(vals, dtype=np.float64)
        eval_table[sys_name] = per_class_fnr_at_fpr(
            dev_scores=arr[dev_mask],
            dev_labels=labels[dev_mask],
            test_scores=arr[test_mask],
            test_labels=labels[test_mask],
            test_classes=[c for c, m in zip(classes, test_mask) if m],
            target_fpr=0.05,
            dev_is_exact_copy=is_exact[dev_mask],
            diagnostic_only_fnr_threshold=0.25,
        )

    # Save compact gzipped per-pair numeric table (NO copyrighted prose; <1MB for fast Colab sync-down!)
    pair_out = OUT_DIR / "h1_pair_scores.jsonl.gz"
    with gzip.open(pair_out, "wt", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            rec = {
                "id": r["id"],
                "source_family": r["source_family"],
                "genre": r["genre"],
                "corruption_class": r["corruption_class"],
                "stratum": r["stratum"],
                "label": r["label"],
                "is_exact_copy": r["is_exact_copy"],
                "split": r["split"],
                "token_change_fraction": r["token_change_fraction"],
                **det_details[i],
                "scores": {k: round(v[i], 6) for k, v in scores.items()},
            }
            f.write(json.dumps(rec) + "\n")

    summary = {
        "burst": "W2.1-W2.3",
        "elapsed_seconds": round(time.time() - t0, 2),
        "n_pairs": n_pairs,
        "dev_count": int(dev_mask.sum()),
        "test_count": int(test_mask.sum()),
        "dev_noncopy_positives": int((dev_mask & (labels == 1) & (~is_exact)).sum()),
        "encoder_runtime": encoder_runtime,
        "redraft_verify_v2_witness_free_weights": {
            "minicheck_bidir_worst": wm,
            "deberta_nli_bidir_worst": wd,
            "roberta_nli_bidir_worst": wr,
            "deterministic_checkFacts_cue": wt,
            "dev_tuned_recall_at_5fpr": round(best_obj, 5),
        },
        "pair_scores_sha256": hashlib.sha256(pair_out.read_bytes()).hexdigest(),
        "systems": eval_table,
    }
    summary_path = OUT_DIR / "h1_verifier_audit_base.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Compact console headline print
    print("\n=== H1 FROZEN TEST SUMMARY (5% Non-Copy Dev FPR) ===")
    for k, v in eval_table.items():
        print(f"  {k:34s} | AUROC={v['test_overall_auroc']:.4f} | FNR={v['test_overall_fnr']:.4f} | TestFPR={v['test_realized_fpr']:.4f}")
    print(f"EMIT_JSON: {json.dumps({'status': 'ok', 'elapsed_s': summary['elapsed_seconds'], 'n_systems': len(eval_table)})}")


if __name__ == "__main__":
    main()
