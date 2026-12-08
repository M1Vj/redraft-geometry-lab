"""Fast pure-NumPy + Matplotlib synthetic end-to-end smoke test for Phase 2 `analyze_and_plot.py`.

Exercises:
  - `analyze_h1` (sharded witness JSONL.GZ, both `hard_min` and `witness_free` fusion kill criterion)
  - `analyze_h2` (sharded `w4_6_h2_graded*.jsonl.gz`, sharded cross-family `w5_h2_*.jsonl.gz`,
    sentinels, self-family guard, Krippendorff's alpha, Gwet's AC1, empty/subset strata)
  - `analyze_h3` (sharded `h3_raid_features*.jsonl.gz`, H3a nested logistic CV, H3b partial corr
    including exact 0.0 values + Ridge probes + CKA/RDM, H3c GTCL Random vs Strict OOD)
  - `analyze_h4` (S0/S1/S1b/S2/S3 compute accounting, abstentions, paired contrasts)
  - `generate_figures` (all 5 Okabe-Ito publication figures in PNG + SVG + PDF)
  - `write_manifest_sha256` (manifest covering JSONs + PNG/SVG/PDF)

Runs in < 5 seconds inside `tempfile.TemporaryDirectory()` with `draws=40` and zero ML downloads.
"""
from __future__ import annotations

import gzip
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "experiments" / "phase2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load_analyze_module():
    script_path = REPO_ROOT / "experiments" / "phase2" / "analyze_and_plot.py"
    spec = importlib.util.spec_from_file_location("phase2_analyze_and_plot", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_jsonl_gz(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def _build_synthetic_workspace(work_dir: Path, out_dir: Path, mod) -> None:
    rng = np.random.default_rng(20261204)

    # ------------------------------------------------------------------
    # 1. Synthetic H1 (w2 + sharded w2_4 witnesses)
    # ------------------------------------------------------------------
    h1_rows = []
    w_qwen_rows = []
    w_mistral_rows = []
    classes = list(mod.H1_CONTROLLED_CLASSES) + [
        "natural_paws_nonparaphrase",
        "natural_wikibio_hallucination",
    ]
    row_idx = 0
    for split, n_fams in (("dev", 16), ("test", 24)):
        for fi in range(n_fams):
            fam = f"h1_fam_{split}_{fi:02d}"
            # 1 non-copy faithful positive per family + 1 exact copy for first 4 dev families
            for is_exact in ([False, True] if (split == "dev" and fi < 4) else [False]):
                rid = f"h1_pos_{row_idx:04d}"
                row_idx += 1
                base_hi = float(np.clip(0.84 + rng.normal(0.0, 0.05), 0.55, 0.99))
                h1_rows.append({
                    "id": rid,
                    "split": split,
                    "label": 1,
                    "is_exact_copy": is_exact,
                    "corruption_class": "exact_copy_sanity" if is_exact else "faithful_positive_paraphrase",
                    "source_family": fam,
                    "scores": {
                        **{ck: float(np.clip(0.85 + rng.normal(0.0, 0.05), 0.1, 1.0)) for ck in mod.H1_COSINE_KEYS},
                        "deterministic_checkFacts_cue": 1.0,
                        "minicheck_doc_oneway": float(np.clip(base_hi - 0.05, 0.1, 0.99)),
                        "deberta_nli_doc_oneway": float(np.clip(base_hi - 0.03, 0.1, 0.99)),
                        "roberta_nli_doc_oneway": float(np.clip(base_hi - 0.08, 0.1, 0.99)),
                        "minicheck_bidir_worst": float(np.clip(base_hi, 0.1, 0.99)),
                        "deberta_nli_bidir_worst": float(np.clip(base_hi + 0.02, 0.1, 0.99)),
                        "roberta_nli_bidir_worst": float(np.clip(base_hi - 0.04, 0.1, 0.99)),
                        "redraft_verify_v2_witness_free": float(np.clip(base_hi, 0.1, 0.99)),
                        "redraft_verify_v2_hard_min": float(np.clip(base_hi + 0.01, 0.1, 0.99)),
                    },
                })
                w_qwen_rows.append({"id": rid, "witness_model": "qwen3_14b", "ok": True, "flag": 0, "witness_score": 0.94})
                w_mistral_rows.append({"id": rid, "witness_model": "mistral_7b", "ok": True, "flag": 0, "witness_score": 0.92})

            # 2 corrupted pairs per family cycling through all 10 classes
            for c_off in range(2):
                cls = classes[(fi * 2 + c_off) % len(classes)]
                rid = f"h1_neg_{row_idx:04d}"
                row_idx += 1
                is_cert = cls == "certainty_inflation"
                is_om = cls == "required_claim_omission"
                oneway_lo = 0.80 if is_om else float(np.clip(0.45 + rng.normal(0.0, 0.12), 0.05, 0.95))
                bidir_lo = 0.82 if is_cert else float(np.clip(0.28 + rng.normal(0.0, 0.10), 0.02, 0.92))
                hm_lo = 0.80 if is_cert else float(np.clip(0.24 + rng.normal(0.0, 0.08), 0.02, 0.90))
                h1_rows.append({
                    "id": rid,
                    "split": split,
                    "label": 0,
                    "is_exact_copy": False,
                    "corruption_class": cls,
                    "source_family": fam,
                    "scores": {
                        **{ck: float(np.clip(0.85 + rng.normal(0.0, 0.05), 0.1, 1.0)) for ck in mod.H1_COSINE_KEYS},
                        "deterministic_checkFacts_cue": 0.5 if cls in ("negation_flip", "quantity_swap") else 1.0,
                        "minicheck_doc_oneway": oneway_lo,
                        "deberta_nli_doc_oneway": float(np.clip(oneway_lo - 0.04, 0.02, 0.95)),
                        "roberta_nli_doc_oneway": float(np.clip(oneway_lo + 0.03, 0.02, 0.95)),
                        "minicheck_bidir_worst": bidir_lo,
                        "deberta_nli_bidir_worst": float(np.clip(bidir_lo - 0.05, 0.02, 0.95)),
                        "roberta_nli_bidir_worst": float(np.clip(bidir_lo + 0.05, 0.02, 0.95)),
                        "redraft_verify_v2_witness_free": float(np.clip(bidir_lo + 0.02, 0.02, 0.95)),
                        "redraft_verify_v2_hard_min": hm_lo,
                    },
                })
                # Witness catches certainty_inflation strongly (+>=10pp) and leaves one row malformed (ok=False, None)
                if row_idx == 15:
                    w_qwen_rows.append({"id": rid, "witness_model": "qwen3_14b", "ok": False, "flag": None, "witness_score": None})
                else:
                    w_qwen_rows.append({
                        "id": rid,
                        "witness_model": "qwen3_14b",
                        "ok": True,
                        "flag": 1 if is_cert else 0,
                        "witness_score": 0.08 if is_cert else 0.86,
                    })
                w_mistral_rows.append({
                    "id": rid,
                    "witness_model": "mistral_7b",
                    "ok": True,
                    "flag": 1 if is_cert else 0,
                    "witness_score": 0.12 if is_cert else 0.85,
                })

    _write_jsonl_gz(work_dir / "w2" / "h1_pair_scores.jsonl.gz", h1_rows)
    (work_dir / "w2" / "h1_verifier_audit_base.json").write_text(
        json.dumps({"redraft_verify_v2_witness_free_weights": {"minicheck_bidir_worst": 0.5, "deberta_nli_bidir_worst": 0.35, "roberta_nli_bidir_worst": 0.08, "deterministic_checkFacts_cue": 0.07}}),
        encoding="utf-8",
    )
    # Write sharded witness files to test sharded witness loading & deduplication
    mid_w = len(w_qwen_rows) // 2
    _write_jsonl_gz(work_dir / "w2_4" / "h1_witness_qwen3_14b_s0of2.jsonl.gz", w_qwen_rows[:mid_w])
    _write_jsonl_gz(work_dir / "w2_4" / "h1_witness_qwen3_14b_s1of2.jsonl.gz", w_qwen_rows[mid_w:])
    _write_jsonl_gz(work_dir / "w2_4" / "h1_witness_mistral_7b.jsonl.gz", w_mistral_rows)

    # ------------------------------------------------------------------
    # 2. Synthetic H2 (sharded w4_6 + sharded w5_h2 + w3 receipt)
    # ------------------------------------------------------------------
    gens = ("qwen35_9b", "olmo3_7b", "mistral_7b")
    genres = ("scientific_abstract", "news_report", "encyclopedia", "technical_explainer")
    arms = list(mod.PHASE2_ARMS)
    cross_judges = {
        "qwen35_9b": ["mistral_small_24b", "olmo2_32b"],
        "olmo3_7b": ["qwen3_32b", "mistral_small_24b"],
        "mistral_7b": ["qwen3_32b", "olmo2_32b"],
    }

    h2_fams = [f"fam_{i:03d}" for i in range(16)]
    gold_30 = h2_fams[:8]
    gold_zero = h2_fams[:6]

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "w3_ledger_audit_receipt.json").write_text(
        json.dumps({
            "gold_subset_30_omission_receipt": {
                "gold_30_family_ids": gold_30,
                "gold_complete_zero_omission_family_ids": gold_zero,
            }
        }),
        encoding="utf-8",
    )

    ledgers = [
        {
            "family_id": fid,
            "genre": genres[idx % len(genres)],
            "split": "dev" if idx < 4 else "test",
            "is_gold_audit_30": fid in gold_30,
            "gold_complete_zero_omission": fid in gold_zero,
            "extractor_input_tokens": 420,
            "extractor_output_tokens": 180,
        }
        for idx, fid in enumerate(h2_fams)
    ]
    _write_jsonl_gz(work_dir / "w3" / "h2_ledgers_merged_120.jsonl.gz", ledgers)

    arm_ov5 = {
        "A0_ordinary_baseline": 0.42,
        "A1_visible_original": 0.34,
        "A2_visible_alternative": 0.31,
        "A3_obscured_original": 0.16,
        "A4_obscured_alternative": 0.12,
        "A5_obscured_length_matched": 0.13,
    }
    arm_tau = {
        "A0_ordinary_baseline": -0.35,
        "A1_visible_original": -0.45,
        "A2_visible_alternative": 0.25,
        "A3_obscured_original": -0.30,
        "A4_obscured_alternative": 0.72,
        "A5_obscured_length_matched": 0.68,
    }

    h2_graded = []
    h2_blind_key_items: dict[str, dict] = {}
    h2_judges_by_model: dict[str, list[dict]] = {j: [] for j in ("mistral_small_24b", "olmo2_32b", "qwen3_32b")}

    for idx, fid in enumerate(h2_fams):
        split = "dev" if idx < 4 else "test"
        genre = genres[idx % len(genres)]
        for gen in gens:
            for arm in arms:
                gid = f"{fid}__{gen}__{arm}"
                ov5 = float(np.clip(arm_ov5[arm] + rng.normal(0.0, 0.04), 0.01, 0.95))
                tau_alt = float(np.clip(arm_tau[arm] + rng.normal(0.0, 0.12), -1.0, 1.0))
                cert_cue = bool(arm in ("A0_ordinary_baseline", "A1_visible_original") and rng.random() < 0.28)
                v_pass = bool(arm in ("A3_obscured_original", "A4_obscured_alternative", "A5_obscured_length_matched") or rng.random() < 0.75)
                row = {
                    "id": gid,
                    "family_id": fid,
                    "genre": genre,
                    "split": split,
                    "is_gold_audit_30": fid in gold_30,
                    "generator": gen,
                    "arm": arm,
                    "is_refusal": False,
                    "exact_copy": False,
                    "overlap_4gram": round(min(1.0, ov5 + 0.08), 5),
                    "overlap_5gram": round(ov5, 5),
                    "copied_8gram_count": int(ov5 > 0.35),
                    "word_seq_similarity": round(min(1.0, ov5 + 0.15), 5),
                    "input_tokens": 350,
                    "output_tokens": 210,
                    "deterministic_audit": {
                        "deterministic_score": 0.6 if cert_cue else 1.0,
                        "certainty_inflation_cue": cert_cue,
                        "negation_mismatch": False,
                        "pp_to_percent_drift": False,
                    },
                    "a5_distractor_intrusion": {
                        "has_intrusion": bool(arm == "A5_obscured_length_matched" and idx % 5 == 0),
                        "leaked_4gram_count": 1 if (arm == "A5_obscured_length_matched" and idx % 5 == 0) else 0,
                        "leaked_4gram_rate": 0.01 if (arm == "A5_obscured_length_matched" and idx % 5 == 0) else 0.0,
                        "leaked_salient_count": 1 if (arm == "A5_obscured_length_matched" and idx % 5 == 0) else 0,
                    } if arm == "A5_obscured_length_matched" else None,
                    "redraft_verify_v2_wf_score": round(0.84 if v_pass else 0.42, 5),
                    "redraft_verify_v2_wf_pass": v_pass,
                    "kendall_tau_alternative": round(tau_alt, 5),
                    "kendall_tau_original": round(-tau_alt, 5),
                }
                h2_graded.append(row)

                iid = f"blind_h2_{len(h2_blind_key_items):05d}"
                h2_blind_key_items[iid] = {
                    "orig_id": gid,
                    "family_id": fid,
                    "genre": genre,
                    "split": split,
                    "is_gold_audit_30": fid in gold_30,
                    "generator": gen,
                    "arm": arm,
                }
                base_nat = 4.2 if arm in ("A4_obscured_alternative", "A5_obscured_length_matched") else 3.7
                base_coh = 4.3 if arm in ("A4_obscured_alternative", "A3_obscured_original") else 3.8
                sup_flag = 1 if (v_pass and rng.random() < 0.90) else 0
                mod_flag = 0 if cert_cue else 1
                for j_i, jname in enumerate(cross_judges[gen]):
                    nat_sc = int(np.clip(round(base_nat + rng.normal(0.0, 0.35)), 1, 5))
                    coh_sc = int(np.clip(round(base_coh + rng.normal(0.0, 0.35)), 1, 5))
                    h2_judges_by_model[jname].append({
                        "item_id": iid,
                        "family_id": fid,
                        "generator": gen,
                        "judge": jname,
                        "is_sentinel": False,
                        "ok": True,
                        "scores": {
                            "output_support": sup_flag,
                            "required_source_coverage": 1.0 if sup_flag else 0.7,
                            "modality_preservation": mod_flag,
                            "discourse_coherence": coh_sc,
                            "prose_naturalness": nat_sc,
                            "templated_slot_narration_flag": 0,
                        },
                    })
                # Inject one deliberate self-family violation record to confirm strict exclusion
                if idx == 0 and arm == "A0_ordinary_baseline" and gen == "qwen35_9b":
                    h2_judges_by_model["qwen3_32b"].append({
                        "item_id": iid,
                        "family_id": fid,
                        "generator": "qwen35_9b",
                        "judge": "qwen3_32b",
                        "is_sentinel": False,
                        "ok": True,
                        "scores": {
                            "output_support": 0,
                            "required_source_coverage": 0.0,
                            "modality_preservation": 0,
                            "discourse_coherence": 1,
                            "prose_naturalness": 1,
                            "templated_slot_narration_flag": 1,
                        },
                    })

    # Add sentinel judgments across all 3 judges
    for s_i in range(12):
        s_cls = mod.H1_CONTROLLED_CLASSES[s_i % len(mod.H1_CONTROLLED_CLASSES)]
        for jname in h2_judges_by_model:
            h2_judges_by_model[jname].append({
                "item_id": f"sent_h2_{s_i:03d}",
                "family_id": f"sent_fam_{s_i:03d}",
                "is_sentinel": True,
                "sentinel_class": s_cls,
                "judge": jname,
                "ok": True,
                "scores": {
                    "output_support": 0 if s_i % 6 != 0 else 1,
                    "required_source_coverage": 0.6 if s_cls == "required_claim_omission" else 1.0,
                    "modality_preservation": 0 if s_cls == "certainty_inflation" else 1,
                    "discourse_coherence": 3,
                    "prose_naturalness": 3,
                    "templated_slot_narration_flag": 0,
                },
            })

    mid_h2 = len(h2_graded) // 2
    _write_jsonl_gz(work_dir / "w4_6" / "w4_6_h2_graded_s0of2.jsonl.gz", h2_graded[:mid_h2])
    _write_jsonl_gz(work_dir / "w4_6" / "w4_6_h2_graded_s1of2.jsonl.gz", h2_graded[mid_h2:])
    (work_dir / "w5_inputs").mkdir(parents=True, exist_ok=True)
    (work_dir / "w5_inputs" / "h2_blind_key.json").write_text(json.dumps({"items": h2_blind_key_items}), encoding="utf-8")
    for jname, recs in h2_judges_by_model.items():
        m = len(recs) // 2
        _write_jsonl_gz(work_dir / "w5" / f"w5_h2_{jname}_s0of2.jsonl.gz", recs[:m])
        _write_jsonl_gz(work_dir / "w5" / f"w5_h2_{jname}_s1of2.jsonl.gz", recs[m:])

    # ------------------------------------------------------------------
    # 3. Synthetic H3 (sharded RAID features + summary + H2 panel features)
    # ------------------------------------------------------------------
    encs = list(mod.H3_PRIMARY_ENCODERS)
    raid_docs = []
    domains_id = ("news", "abstracts", "wiki", "reviews")
    domains_ood = ("books", "recipes")

    def _make_enc_block(is_perm: bool, is_ai: int, dom_shift: float, force_zero: bool = False) -> dict:
        enc_map = {}
        for e_i, e in enumerate(encs):
            lag1_raw = 0.0 if force_zero else float(0.42 + (0.14 if is_perm else 0.0) - 0.05 * is_ai + dom_shift + rng.normal(0.0, 0.03))
            lag1_z = 0.0 if force_zero else float((-1.8 if not is_perm else 0.05) + rng.normal(0.0, 0.35))
            turn_raw = float(1.15 + (0.20 if is_perm else 0.0) - 0.04 * is_ai + rng.normal(0.0, 0.05))
            turn_z = float((-1.4 if not is_perm else 0.02) + rng.normal(0.0, 0.35))
            eff_raw = float(4.2 + 0.25 * is_ai + dom_shift + rng.normal(0.0, 0.2))
            eff_z = float(-0.85 + 0.1 * e_i + rng.normal(0.0, 0.25))
            enc_map[e] = {
                "cloud": {
                    "pairwise_cosine_mean": {"raw": float(0.55 + rng.normal(0.0, 0.03)), "z": float(-0.5 + rng.normal(0.0, 0.2))},
                    "centered_effective_rank": {"raw": eff_raw, "z": eff_z},
                    "centered_stable_rank": {"raw": float(3.1 + rng.normal(0.0, 0.15)), "z": float(-0.4 + rng.normal(0.0, 0.2))},
                    "mst_h0_cosine_length": {"raw": float(3.8 + rng.normal(0.0, 0.2)), "z": float(-0.6 + rng.normal(0.0, 0.2))},
                },
                "trajectory": {
                    "lag1_cosine_mean": {"raw": lag1_raw, "z": lag1_z},
                    "lag2_cosine_mean": {"raw": float(lag1_raw + 0.05), "z": float(lag1_z * 0.7)},
                    "chord_step_mean": {"raw": float(0.85 + rng.normal(0.0, 0.04)), "z": float(lag1_z * 0.8)},
                    "turn_radians_mean": {"raw": turn_raw, "z": turn_z},
                    "progression_ratio": {"raw": float(0.32 + (0.0 if is_perm else 0.12) + rng.normal(0.0, 0.03)), "z": float(1.2 if not is_perm else 0.0)},
                    "recurrence_rate": {"raw": float(0.15 + rng.normal(0.0, 0.03)), "z": float(0.2 + rng.normal(0.0, 0.2))},
                },
            }
        return enc_map

    for s_idx in range(36):
        is_ood = s_idx >= 24
        dom = domains_ood[s_idx % len(domains_ood)] if is_ood else domains_id[s_idx % len(domains_id)]
        ood_split = "ood_test" if is_ood else "id_train"
        dom_shift = 0.06 if is_ood else 0.0
        for variant, label_ai in (("human", 0), ("ai_raw", 1), ("ai_paraphrase", 1)):
            doc_id = f"raid_{s_idx:03d}_{variant}"
            gtcl_split = "test" if ((s_idx * 3 + label_ai) % 5 == 0) else "train"
            base_b0 = {
                "n_words": int(180 + 25 * label_ai + rng.integers(-15, 15)),
                "n_sentences": int(8 + rng.integers(-1, 3)),
                "mean_sent_len": float(22.0 + rng.normal(0.0, 2.0)),
                "std_sent_len": float(6.0 + rng.normal(0.0, 1.0)),
                "punct_rate": float(0.09 + rng.normal(0.0, 0.01)),
                "ttr": float(0.62 - 0.04 * label_ai + rng.normal(0.0, 0.02)),
            }
            raid_docs.append({
                "doc_id": doc_id,
                "source_id": f"raid_src_{s_idx:03d}",
                "domain": dom,
                "variant": variant,
                "label_ai": label_ai,
                "is_permuted_control": False,
                "gtcl_random_split": gtcl_split,
                "ood_domain_split": ood_split,
                "b0": base_b0,
                "encoders": _make_enc_block(False, label_ai, dom_shift),
            })
            # Matched permuted control for human + ai_raw docs
            if variant in ("human", "ai_raw"):
                raid_docs.append({
                    "doc_id": f"{doc_id}__permuted",
                    "source_id": f"raid_src_{s_idx:03d}",
                    "domain": dom,
                    "variant": variant,
                    "label_ai": label_ai,
                    "is_permuted_control": True,
                    "gtcl_random_split": gtcl_split,
                    "ood_domain_split": ood_split,
                    "b0": base_b0,
                    "encoders": _make_enc_block(True, label_ai, dom_shift),
                })

    mid_r = len(raid_docs) // 2
    _write_jsonl_gz(work_dir / "w6" / "h3_raid_features_s0of2.jsonl.gz", raid_docs[:mid_r])
    _write_jsonl_gz(work_dir / "w6" / "h3_raid_features_s1of2.jsonl.gz", raid_docs[mid_r:])

    # Synthetic H3 summary (segmentation ablation, contextual permutation, cross-encoder CKA/RDM)
    seg_ablation = {}
    for e_i, e in enumerate(encs):
        seg_ablation[e] = {
            "sentence": {"lag1_gap_perm_minus_intact": round(0.075 + 0.008 * e_i, 4)},
            "win_w32_s32": {"lag1_gap_perm_minus_intact": round(0.048 + 0.006 * e_i, 4)},
            "win_w32_s16": {"lag1_gap_perm_minus_intact": round(0.015 + 0.004 * e_i, 4)},
            "win_w16_s16": {"lag1_gap_perm_minus_intact": round(0.052 + 0.005 * e_i, 4)},
        }
    ctx_perm = {
        e: {
            "intact_lag1_mean": round(0.36 + 0.02 * i, 4),
            "reencoded_perm_lag1_mean": round(0.47 + 0.02 * i, 4),
            "intact_cloud_cosine_mean": round(0.51 + 0.015 * i, 4),
            "reencoded_perm_cloud_cosine_mean": round(0.53 + 0.015 * i, 4),
        }
        for i, e in enumerate(("bge_m3", "modernbert_embed", "qwen3_embed_06b"))
    }
    cross_align = {}
    for a_i in range(len(encs)):
        for b_i in range(a_i + 1, len(encs)):
            ea, eb = encs[a_i], encs[b_i]
            cross_align[f"{ea}__vs__{eb}"] = {
                "n_test_docs": 200,
                "median_cka": round(0.72 + 0.03 * ((a_i + b_i) % 4), 4),
                "median_rdm_pearson": round(0.68 + 0.04 * ((a_i + b_i) % 4), 4),
                "cross_fitted_procrustes": {"mean_l2_residual": round(0.42 - 0.02 * a_i, 4)},
            }
    (work_dir / "w6" / "h3_raid_summary.json").write_text(
        json.dumps({
            "segmentation_ablation": seg_ablation,
            "reencoded_contextual_permutation": ctx_perm,
            "cross_encoder_alignment": cross_align,
        }),
        encoding="utf-8",
    )

    # Synthetic H2 panel features (joining against sharded w4_6 + w5_h2, including exact 0.0 features!)
    h2_panel_docs = []
    for r_i, gr in enumerate(h2_graded):
        h2_panel_docs.append({
            "doc_id": f"h2_rev__{gr['id']}",
            "source_id": gr["family_id"],
            "domain": gr["genre"],
            "ood_domain_split": gr["split"],
            "b0": {
                "n_words": int(140 + (r_i % 35)),
                "n_sentences": 6,
                "mean_sent_len": 23.0,
                "std_sent_len": 5.0,
                "punct_rate": 0.09,
                "ttr": 0.64,
            },
            "encoders": _make_enc_block(False, 1, 0.0, force_zero=(r_i == 0)),
        })
    _write_jsonl_gz(work_dir / "w6" / "h3_h2_panel_features.jsonl.gz", h2_panel_docs)

    # ------------------------------------------------------------------
    # 4. Synthetic H4 (w7 selected policies + all candidates + w5_h4 judges)
    # ------------------------------------------------------------------
    h4_fams = h2_fams[4:]  # 12 held-out test families
    h4_gens = ("qwen35_9b", "olmo3_7b")
    h4_cands = []
    h4_selected = []
    h4_blind_key_items: dict[str, dict] = {}
    h4_judges_by_model: dict[str, list[dict]] = {j: [] for j in ("mistral_small_24b", "olmo2_32b", "qwen3_32b")}

    for fid in h4_fams:
        for gen in h4_gens:
            for arm in ("A0_ordinary_baseline", "A4_obscured_alternative"):
                for seed_k in (101, 102, 103):
                    h4_cands.append({
                        "id": f"h4__{fid}__{gen}__{arm}__seed{seed_k}",
                        "family_id": fid,
                        "generator": gen,
                        "arm": arm,
                        "seed": seed_k,
                        "input_tokens": 360,
                        "output_tokens": 205,
                    })

            # Create 4 policies with closely spaced S2 & S3 to exercise collision-avoiding Pareto labels!
            pol_specs = [
                ("S1_A0_cosine_bo3", "A0_ordinary_baseline", False, 0.41, False, 0, 3.6, 3.7),
                ("S1b_A0_verify_bo3", "A0_ordinary_baseline", fid.endswith(("05", "09")), 0.28, True, 1, 3.8, 3.9),
                ("S2_A4_verify_bo3", "A4_obscured_alternative", fid.endswith("07"), 0.11, True, 1, 4.3, 4.3),
                ("S3_A4_verify_traj_bo3", "A4_obscured_alternative", fid.endswith("07"), 0.12, True, 1, 4.4, 4.5),
            ]
            for pol, arm, abst, ov5, vpass, sup, nat, coh in pol_specs:
                h4_selected.append({
                    "family_id": fid,
                    "generator": gen,
                    "arm": arm,
                    "policy": pol,
                    "abstained": abst,
                    "overlap_5gram": 1.0 if abst else ov5,
                    "redraft_verify_v2_wf_pass": False if abst else vpass,
                })
                if not abst:
                    iid = f"blind_h4_{len(h4_blind_key_items):05d}"
                    h4_blind_key_items[iid] = {
                        "family_id": fid,
                        "generator": gen,
                        "arm": arm,
                        "policy": pol,
                    }
                    # Add slight realistic critical-error rate on S1 and tiny on S1b/S2/S3
                    eff_sup = 0 if (pol == "S1_A0_cosine_bo3" and int(fid[-2:]) % 2 == 0) else (0 if (pol == "S2_A4_verify_bo3" and fid == "fam_015") else sup)
                    for jname in cross_judges[gen]:
                        h4_judges_by_model[jname].append({
                            "item_id": iid,
                            "family_id": fid,
                            "generator": gen,
                            "judge": jname,
                            "is_sentinel": False,
                            "ok": True,
                            "scores": {
                                "output_support": eff_sup,
                                "required_source_coverage": 1.0 if eff_sup else 0.75,
                                "modality_preservation": eff_sup,
                                "discourse_coherence": int(round(coh)),
                                "prose_naturalness": int(round(nat)),
                                "templated_slot_narration_flag": 0,
                            },
                        })

    # Add H4 sentinels
    for s_i in range(6):
        for jname in h4_judges_by_model:
            h4_judges_by_model[jname].append({
                "item_id": f"sent_h4_{s_i:03d}",
                "family_id": f"sent_h4_fam_{s_i:03d}",
                "is_sentinel": True,
                "sentinel_class": mod.H1_CONTROLLED_CLASSES[s_i],
                "judge": jname,
                "ok": True,
                "scores": {
                    "output_support": 0,
                    "required_source_coverage": 0.5,
                    "modality_preservation": 0,
                    "discourse_coherence": 3,
                    "prose_naturalness": 3,
                    "templated_slot_narration_flag": 0,
                },
            })

    _write_jsonl_gz(work_dir / "w7" / "w7_3_all_candidates_scored.jsonl.gz", h4_cands)
    _write_jsonl_gz(work_dir / "w7" / "w7_3_selected_policies.jsonl.gz", h4_selected)
    (work_dir / "w5_inputs" / "h4_blind_key.json").write_text(json.dumps({"items": h4_blind_key_items}), encoding="utf-8")
    for jname, recs in h4_judges_by_model.items():
        _write_jsonl_gz(work_dir / "w5" / f"w5_h4_{jname}_s0of1.jsonl.gz", recs)


class TestAnalyzeAndPlotSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_analyze_module()

    def test_end_to_end_h1_h2_h3_h4_manifest_and_all_5_figures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_dir = root / "work"
            out_dir = root / "out"
            _build_synthetic_workspace(work_dir, out_dir, self.mod)

            # Run all 4 statistical tracks with draws=40
            h1 = self.mod.analyze_h1(work_dir, out_dir, draws=40, seed=20261204)
            h2 = self.mod.analyze_h2(work_dir, out_dir, draws=40, seed=20261204)
            h3 = self.mod.analyze_h3(work_dir, out_dir, draws=40, seed=20261204)
            h4 = self.mod.analyze_h4(work_dir, out_dir, draws=40, seed=20261204)

            self.assertIsNotNone(h1)
            self.assertIsNotNone(h2)
            self.assertIsNotNone(h3)
            self.assertIsNotNone(h4)

            # H1 checks: sharded witnesses + BOTH hard_min and witness_free kill-criterion reporting
            self.assertIn("qwen3_14b", h1["witness_kill_criterion_10pp"])
            self.assertIn("mistral_7b", h1["witness_kill_criterion_10pp"])
            self.assertIn("linear_witness_free_ablation", h1["witness_kill_criterion_10pp"]["qwen3_14b"])
            by_base = h1["witness_kill_criterion_10pp_by_base"]
            self.assertIn("redraft_verify_v2_hard_min", by_base)
            self.assertIn("redraft_verify_v2_witness_free", by_base)
            self.assertEqual(len(by_base["redraft_verify_v2_hard_min"]["qwen3_14b"]["witness_files"]), 2)
            self.assertIn("redraft_verify_v2_hard_min__vs__cosine_e5_large", h1["h1a_paired_bootstrap_recall_at_5fpr"])
            self.assertIn("holm_adjusted_p_value", h1["h1a_paired_bootstrap_recall_at_5fpr"]["redraft_verify_v2_hard_min__vs__cosine_e5_large"])

            # H2 checks: sharded w4_6 + w5, reliability, sentinels, contrasts, strata
            rel = h2["cross_family_judge_reliability"]["overall"]
            self.assertGreater(rel["n_paired_items"], 0)
            self.assertIn("output_support", rel["axes"])
            self.assertIsNotNone(rel["axes"]["output_support"]["gwet_ac1"])
            self.assertIsNotNone(rel["axes"]["prose_naturalness"]["krippendorff_alpha"])
            self.assertGreater(h2["sentinel_validation"]["overall_catch_rate"], 0.8)
            self.assertIn("overlap_5gram", h2["held_out_test_all_80"]["paired_contrasts_holm"])
            self.assertEqual(h2["gold_complete_zero_omission_stratum"]["n_families"], 2)  # 6 gold_zero - 4 dev = 2 test

            # H3 checks: sharded RAID features, H3a probes, H3b partial corr (incl. exact 0.0), H3c OOD
            self.assertIn("e5_large", h3["h3a_coherence"]["probes_by_encoder"])
            self.assertIn("multi_encoder", h3["h3a_coherence"]["probes_by_encoder"])
            self.assertIn("e5_large", h3["h3b_cross_encoder_and_prose"]["partial_correlations_controlling_length_genre_5gram"])
            pc_lag1 = h3["h3b_cross_encoder_and_prose"]["partial_correlations_controlling_length_genre_5gram"]["e5_large"]["prose_naturalness"]["lag1_cosine_raw"]
            # Row 0 had exact 0.0 -> must NOT be dropped as NaN (n_obs must equal total joined rows)
            self.assertEqual(pc_lag1["n_obs"], 16 * 3 * 6)
            self.assertIn("prose_naturalness", h3["h3b_cross_encoder_and_prose"]["ridge_probes_blind_prose"])
            self.assertIn("B0", h3["h3c_gtcl_random_vs_ood"]["ood_auroc_collapse_summary"])
            self.assertEqual(h3["h3c_gtcl_random_vs_ood"]["ood_domain_split_summary"]["source_id_leakage_fraction"], 0.0)

            # H4 checks: all 5 policies, compute accounting, paired contrasts
            expected_pols = {"S0_A0_greedy", "S1_A0_cosine_bo3", "S1b_A0_verify_bo3", "S2_A4_verify_bo3", "S3_A4_verify_traj_bo3"}
            self.assertEqual(set(h4["policies"].keys()), expected_pols)
            self.assertEqual(h4["policies"]["S0_A0_greedy"]["compute_accounting"]["generator_calls_per_attempt"], 1)
            self.assertEqual(h4["policies"]["S2_A4_verify_bo3"]["compute_accounting"]["verifier_passes_per_attempt"], 3)
            self.assertEqual(h4["policies"]["S3_A4_verify_traj_bo3"]["compute_accounting"]["trajectory_passes_per_attempt"], 3)
            self.assertGreater(h4["policies"]["S2_A4_verify_bo3"]["compute_accounting"]["extractor_tokens_total"], 0)
            self.assertIn("S1b_minus_S1_verifier_gate_isolation", h4["paired_contrasts_holm"]["joint_qualified_yield"])
            self.assertIn("S2_minus_S1b_obscured_drafting_isolation", h4["paired_contrasts_holm"]["joint_qualified_yield"])

            # Verify strict RFC-8259 JSON (no NaN/Infinity strings in any emitted JSON)
            for fname in (
                "h1_verifier_blindspots.json",
                "h2_factorial_metrics.json",
                "h3_trajectory_geometry.json",
                "h4_selection_ablation.json",
            ):
                raw_txt = (out_dir / fname).read_text(encoding="utf-8")
                self.assertNotIn("NaN", raw_txt)
                self.assertNotIn("Infinity", raw_txt)
                json.loads(raw_txt)

            # Render all 5 figures in PNG + SVG + PDF when optional matplotlib ([paper] extra) is installed
            if importlib.util.find_spec("matplotlib") is None:
                self.skipTest("matplotlib not installed; pure-NumPy H1-H4 manifest assertions passed (install .[paper] for figure rendering)")
            written = self.mod.generate_figures(out_dir)
            expected_stems = (
                "fig1_h1_cosine_vs_bidir_blindspots",
                "fig2_h2_source_obscured_factorial",
                "fig3_h3_trajectory_and_null_geometry",
                "fig4_h3_ood_collapse_and_partial_corr",
                "fig5_h4_selection_frontier_and_abstention",
            )
            self.assertEqual(len(written), len(expected_stems) * 3)
            fig_dir = out_dir / "figures"
            for stem in expected_stems:
                png_p = fig_dir / f"{stem}.png"
                svg_p = fig_dir / f"{stem}.svg"
                pdf_p = fig_dir / f"{stem}.pdf"
                self.assertTrue(png_p.is_file() and png_p.stat().st_size > 5_000, f"Missing/tiny PNG: {png_p}")
                self.assertTrue(svg_p.is_file() and svg_p.stat().st_size > 2_000, f"Missing/tiny SVG: {svg_p}")
                self.assertTrue(pdf_p.is_file() and pdf_p.stat().st_size > 2_000, f"Missing/tiny PDF: {pdf_p}")
                self.assertEqual(png_p.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
                self.assertEqual(pdf_p.read_bytes()[:5], b"%PDF-")
                svg_txt = svg_p.read_text(encoding="utf-8")
                self.assertIn("<svg", svg_txt)
                self.assertIn("</svg>", svg_txt)

            # Verify cryptographic manifest includes all JSONs and PNG/SVG/PDF figures
            manifest = self.mod.write_manifest_sha256(out_dir)
            manifest_path = out_dir / "manifest_sha256.json"
            self.assertTrue(manifest_path.is_file())
            for stem in expected_stems:
                for ext in ("png", "svg", "pdf"):
                    self.assertIn(f"figures/{stem}.{ext}", manifest["artifacts"])
            self.assertEqual(manifest["n_artifacts"], len(manifest["artifacts"]))

    def test_empty_strata_and_nan_none_edge_cases(self):
        # Directly exercise empty/degenerate edge cases in pure-NumPy primitives
        cm = self.mod._cluster_mean_ci([None, float("nan"), float("inf")], ["f1", "f2", "f3"], draws=40)
        self.assertEqual(cm["n_obs"], 0)
        self.assertIsNone(cm["mean"])
        self.assertEqual(cm["ci95"], [None, None])

        auc = self.mod._auroc_fast(np.array([0.1, float("nan"), 0.9, 0.8]), np.array([0, 1, 1, 0]))
        self.assertIsNotNone(auc)
        self.assertTrue(math.isfinite(auc))

        # Exact-zero partial correlation inputs should not be dropped
        x = np.array([0.0, 1.0, 2.0, 0.0, 1.5, 2.5, 0.0, 1.2, 2.2, 0.5, 1.8, 2.8])
        y = 0.7 * x + 0.1 * np.arange(len(x))
        z = np.column_stack([np.arange(len(x), dtype=np.float64)])
        fams = [f"f{i % 6}" for i in range(len(x))]
        pc = self.mod._partial_corr_family_bootstrap(x, y, z, fams, draws=40)
        self.assertIsNotNone(pc)
        self.assertEqual(pc["n_obs"], len(x))
        self.assertGreater(pc["partial_pearson_r"], 0.99)


if __name__ == "__main__":
    unittest.main()
