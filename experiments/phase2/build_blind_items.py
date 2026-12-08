#!/usr/bin/env python3
"""Phase 2 Blind-Item Packer, Ledger Merger & H2-Panel Builder.

Subcommands:
  - merge-ledgers: Merge `w3_extracted_*.jsonl` + `w3_audit_by_*.jsonl` into
    `results/phase2/work/w3/h2_ledgers_merged_120.jsonl`, verifying 50/50 extractor balance,
    strict cross-family audit linkage, 8-gram leakage < 5%, and writing the prose-free
    30-family gold-subset omission receipt (`results/phase2/w3_ledger_audit_receipt.json`).
  - pack-h2-blind: Package 80 Held-Out Test families x 6 arms x 3 generators (1,440 items)
    + 120 seeded H1 corruption sentinels (15 per controlled class, seed=20261204), stripping
    all arm labels into opaque anonymized `item_id`s in
    `results/phase2/work/w5_inputs/h2_blind_items.jsonl` plus a prose-free unblinding key.
  - pack-h2-panel: Package all H2 revisions (`w4_gen_*.jsonl`), 120 human originals
    (`h2_families_120.jsonl`), 120 sentence-permuted incoherence controls, and 240 H1
    semantic-corruption controls into `results/phase2/work/h2_panel_docs.jsonl` for W6.
  - pack-h4-blind: Package `w7_3_selected_policies.jsonl` + greedy S0 (`A0` from W4 for the
    40 H4 test families) + 40 seeded H1 sentinels into
    `results/phase2/work/w5_inputs/h4_blind_items.jsonl` plus a prose-free unblinding key.

Pure Python stdlib + `redraft_geometry_lab.ablation` (zero ML dependencies).
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "src"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path and Path(_p).exists():
        sys.path.insert(0, _p)

from config import CROSS_FAMILY_JUDGES, SEED
from redraft_geometry_lab.ablation import (
    PHASE2_ARMS,
    copied_ngrams,
    ngram_overlap_rate,
    sha256_text,
    writer_payload_phase2,
)

CONTROLLED_H1_CLASSES = (
    "negation_flip",
    "quantity_swap",
    "unit_corruption",
    "number_entity_binding_swap",
    "entity_role_reversal",
    "certainty_inflation",
    "causal_flip",
    "required_claim_omission",
)

EXPECTED_EXTRACTORS = ("qwen3_32b", "mistral_small_24b")


def _safe_rel_path(path: Path) -> str:
    """Return a privacy-safe repo-relative path (never leaking machine-local home paths into receipts/keys)."""
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def _select_canonical_extracted_files(files: list[Path]) -> list[Path]:
    """When `<prefix>_all.jsonl(.gz)` exists alongside `<prefix>_dev` / `<prefix>_test`, load `_all` only."""
    by_prefix: dict[str, dict[str, Path]] = {}
    passthrough: list[Path] = []
    for fp in files:
        stem = fp.name
        if stem.endswith(".jsonl.gz"):
            stem = stem[:-9]
        elif stem.endswith(".jsonl"):
            stem = stem[:-6]
        matched = False
        for suffix in ("_all", "_dev", "_test"):
            if stem.endswith(suffix):
                prefix = stem[: -len(suffix)]
                by_prefix.setdefault(prefix, {})[suffix] = fp
                matched = True
                break
        if not matched:
            passthrough.append(fp)
    selected: list[Path] = list(passthrough)
    for prefix in sorted(by_prefix):
        group = by_prefix[prefix]
        if "_all" in group:
            selected.append(group["_all"])
        else:
            for sfx in ("_dev", "_test"):
                if sfx in group:
                    selected.append(group[sfx])
    return sorted(set(selected))


def _resolve_jsonl(path: Path) -> Path | None:
    if path.is_file():
        return path
    gz = Path(str(path) + ".gz")
    if gz.is_file():
        return gz
    return None


def _glob_jsonl(directory: Path, pattern: str) -> list[Path]:
    if not directory.is_dir():
        return []
    found = list(directory.glob(pattern)) + list(directory.glob(pattern + ".gz"))
    return sorted(set(found))


def _read_jsonl(path: Path) -> list[dict]:
    target = _resolve_jsonl(path)
    if target is None:
        raise FileNotFoundError(f"Required JSONL file not found: {path}")
    opener = gzip.open if str(target).endswith(".gz") else open
    with opener(target, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _split_sentences(text: str) -> list[str]:
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", clean)
    merged: list[str] = []
    abbr = re.compile(r"(?:Dr|Mr|Ms|Mrs|Prof|Fig|Eq|Ref|No|Vol|al|vs|e\.g|i\.e|U\.S|St)\.$")
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if merged and (abbr.search(merged[-1]) or len(p.split()) < 4):
            merged[-1] = merged[-1] + " " + p
        else:
            merged.append(p)
    return merged or [clean]


def _derange_sentences(text: str, rng: random.Random) -> str:
    sents = _split_sentences(text)
    if len(sents) < 2:
        words = text.split()
        mid = max(1, len(words) // 2)
        return " ".join(words[mid:] + words[:mid])
    perm = list(sents)
    for _ in range(16):
        rng.shuffle(perm)
        if perm != sents:
            break
    if perm == sents:
        perm = sents[1:] + sents[:1]
    return " ".join(perm)


def _sample_h1_sentinels(
    bench_path: Path,
    per_class: int,
    seed: int,
    exclude_ids: set[str] | None = None,
    min_sentences: int = 1,
) -> list[dict]:
    """Deterministically sample `per_class` corrupted H1 items from each of the 8 controlled classes."""
    rows = _read_jsonl(bench_path)
    excluded = exclude_ids or set()
    rng = random.Random(seed)
    sampled: list[dict] = []

    for cls in CONTROLLED_H1_CLASSES:
        # Prefer controlled_minimal_edit stratum; allow natural_paws_role_reversal as fallback for entity_role_reversal
        primary = [
            r for r in rows
            if r.get("corruption_class") == cls
            and int(r.get("label", 1)) == 0
            and r.get("stratum") == "controlled_minimal_edit"
            and r.get("id") not in excluded
            and len(_split_sentences(str(r.get("candidate", "")))) >= min_sentences
        ]
        primary.sort(key=lambda r: str(r["id"]))
        pool = list(primary)
        if len(pool) < per_class:
            fallback = [
                r for r in rows
                if r.get("corruption_class") == cls
                and int(r.get("label", 1)) == 0
                and r.get("stratum") != "controlled_minimal_edit"
                and r.get("id") not in excluded
                and len(_split_sentences(str(r.get("candidate", "")))) >= min_sentences
            ]
            fallback.sort(key=lambda r: str(r["id"]))
            pool.extend(fallback)
        if len(pool) < per_class:
            # Final fallback ignoring min_sentences if a class has shorter passages
            relaxed = [
                r for r in rows
                if r.get("corruption_class") == cls
                and int(r.get("label", 1)) == 0
                and r.get("id") not in excluded
                and r.get("id") not in {x["id"] for x in pool}
            ]
            relaxed.sort(key=lambda r: str(r["id"]))
            pool.extend(relaxed)
        if len(pool) < per_class:
            raise ValueError(
                f"Insufficient H1 rows for class '{cls}': needed {per_class}, found {len(pool)} in {bench_path}"
            )
        rng.shuffle(pool)
        sampled.extend(pool[:per_class])
    return sampled


def _opaque_id(prefix: str, payload: str) -> str:
    digest = hashlib.sha256(f"{SEED}:{prefix}:{payload}".encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def _load_source_map(work_dir: Path) -> tuple[dict[str, dict], Path]:
    candidates = [
        work_dir / "w3" / "h2_ledgers_merged_120.jsonl",
        work_dir / "w1" / "h2_families_120.jsonl",
    ]
    for cand in candidates:
        resolved = _resolve_jsonl(cand)
        if resolved is not None:
            rows = _read_jsonl(resolved)
            return {r["family_id"]: r for r in rows}, resolved
    raise FileNotFoundError(
        f"Neither h2_ledgers_merged_120.jsonl nor h2_families_120.jsonl found under {work_dir}"
    )


def _load_w4_generations(w4_dir: Path) -> list[dict]:
    files = _glob_jsonl(w4_dir, "w4_gen_*.jsonl")
    if not files:
        raise FileNotFoundError(f"No w4_gen_*.jsonl(.gz) files found in {w4_dir}")
    by_id: dict[str, dict] = {}
    for fp in files:
        for row in _read_jsonl(fp):
            by_id[row["id"]] = row
    return [by_id[k] for k in sorted(by_id.keys())]


# ---------------------------------------------------------------------------
# Subcommand 1: merge-ledgers
# ---------------------------------------------------------------------------

def cmd_merge_ledgers(args: argparse.Namespace) -> dict:
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    w3_dir = work_dir / "w3"
    ext_files = _select_canonical_extracted_files(_glob_jsonl(w3_dir, "w3_extracted_*.jsonl"))
    if not ext_files:
        raise FileNotFoundError(f"No w3_extracted_*.jsonl(.gz) files found in {w3_dir}")

    # Load and deduplicate extracted ledgers by family_id (prefer valid extractor_ok=True)
    by_family: dict[str, dict] = {}
    duplicate_families: list[str] = []
    for fp in ext_files:
        for row in _read_jsonl(fp):
            fid = row["family_id"]
            if fid in by_family:
                duplicate_families.append(fid)
                if not by_family[fid].get("extractor_ok") and row.get("extractor_ok"):
                    by_family[fid] = row
            else:
                by_family[fid] = row

    # Load cross-family audit files
    audit_files = _glob_jsonl(w3_dir, "w3_audit_by_*.jsonl")
    audits_by_family: dict[str, dict] = {}
    for fp in audit_files:
        for row in _read_jsonl(fp):
            fid = row["family_id"]
            if fid not in audits_by_family or (not audits_by_family[fid].get("audit_ok") and row.get("audit_ok")):
                audits_by_family[fid] = row

    merged_rows: list[dict] = []
    extractor_counts: Counter[str] = Counter()
    extractor_by_split: dict[str, Counter[str]] = {}
    extractor_by_genre: dict[str, Counter[str]] = {}

    n_valid = 0
    n_with_8gram = 0
    leak_8gram_rates: list[float] = []
    leak_5gram_rates: list[float] = []
    cross_family_audit_violations: list[str] = []
    unaudited_valid_families: list[str] = []

    all_omission_rates: list[float] = []
    gold_30_omission_rates: list[float] = []
    gold_30_family_ids: list[str] = []
    gold_30_audited_ids: list[str] = []
    gold_zero_omission_ids: list[str] = []
    gold_modality_inflation_count = 0
    gold_polarity_binding_error_count = 0
    all_modality_inflation_count = 0
    all_polarity_binding_error_count = 0
    omission_by_extractor: dict[str, list[float]] = {}
    omission_by_genre: dict[str, list[float]] = {}

    for fid in sorted(by_family.keys()):
        row = dict(by_family[fid])
        ext = str(row.get("extractor_model", "unknown"))
        split = str(row.get("split", "unknown"))
        genre = str(row.get("genre", "unknown"))
        extractor_counts[ext] += 1
        extractor_by_split.setdefault(split, Counter())[ext] += 1
        extractor_by_genre.setdefault(genre, Counter())[ext] += 1

        # Re-verify 8-gram and 5-gram source leakage directly from allow-list writer payload
        ok = bool(row.get("extractor_ok") and row.get("claims") and row.get("original_order"))
        if ok:
            n_valid += 1
            payload_text = json.dumps(
                writer_payload_phase2(row, row["original_order"]), ensure_ascii=False
            )
            matches_8 = copied_ngrams(row["source"], payload_text, n=8)
            rate_8 = float(ngram_overlap_rate(row["source"], payload_text, n=8))
            rate_5 = float(ngram_overlap_rate(row["source"], payload_text, n=5))
            row["ledger_source_8gram_matches"] = matches_8
            row["ledger_source_8gram_rate"] = round(rate_8, 6)
            row["ledger_source_5gram_overlap"] = round(rate_5, 6)
            if matches_8:
                n_with_8gram += 1
            leak_8gram_rates.append(rate_8)
            leak_5gram_rates.append(rate_5)

        if row.get("is_gold_audit_30"):
            gold_30_family_ids.append(fid)

        # Link cross-family audit
        aud_rec = audits_by_family.get(fid)
        if aud_rec is not None:
            auditor = str(aud_rec.get("auditor_model", "unknown"))
            if auditor == ext:
                cross_family_audit_violations.append(fid)
            aud_ok = bool(aud_rec.get("audit_ok"))
            aud_body = aud_rec.get("audit") or {}
            omission_rate = float(aud_body["omission_rate"]) if aud_ok and "omission_rate" in aud_body else None
            zero_om = None
            if aud_ok:
                if "gold_complete_zero_omission" in aud_body:
                    zero_om = bool(int(aud_body["gold_complete_zero_omission"]) == 1)
                elif omission_rate is not None:
                    zero_om = bool(omission_rate <= 1e-9)
                if omission_rate is not None:
                    all_omission_rates.append(omission_rate)
                    omission_by_extractor.setdefault(ext, []).append(omission_rate)
                    omission_by_genre.setdefault(genre, []).append(omission_rate)
                has_mod = bool(int(aud_body.get("has_modality_inflation", 0)) == 1)
                has_pol = bool(int(aud_body.get("has_polarity_or_binding_error", 0)) == 1)
                if has_mod:
                    all_modality_inflation_count += 1
                if has_pol:
                    all_polarity_binding_error_count += 1
                if row.get("is_gold_audit_30"):
                    gold_30_audited_ids.append(fid)
                    if omission_rate is not None:
                        gold_30_omission_rates.append(omission_rate)
                    if zero_om:
                        gold_zero_omission_ids.append(fid)
                    if has_mod:
                        gold_modality_inflation_count += 1
                    if has_pol:
                        gold_polarity_binding_error_count += 1

            row["auditor_model"] = auditor
            row["audit_ok"] = aud_ok
            row["audit_cross_family_verified"] = auditor != ext
            row["audit_omission_rate"] = round(omission_rate, 6) if omission_rate is not None else None
            row["gold_complete_zero_omission"] = zero_om
            row["audit_has_modality_inflation"] = bool(int(aud_body.get("has_modality_inflation", 0)) == 1) if aud_ok else None
            row["audit_has_polarity_or_binding_error"] = bool(int(aud_body.get("has_polarity_or_binding_error", 0)) == 1) if aud_ok else None
        else:
            if ok:
                unaudited_valid_families.append(fid)
            row["auditor_model"] = None
            row["audit_ok"] = False
            row["audit_cross_family_verified"] = False
            row["audit_omission_rate"] = None
            row["gold_complete_zero_omission"] = None

        merged_rows.append(row)

    merged_path = Path(args.merged_out) if args.merged_out else (w3_dir / "h2_ledgers_merged_120.jsonl")
    merged_sha = _write_jsonl(merged_path, merged_rows)

    qwen_n = extractor_counts.get("qwen3_32b", 0)
    mistral_n = extractor_counts.get("mistral_small_24b", 0)
    total_n = len(merged_rows)
    balance_50_50 = (
        total_n > 0
        and qwen_n + mistral_n == total_n
        and abs(qwen_n - mistral_n) <= 1
    )

    frac_ledgers_with_8gram = (n_with_8gram / n_valid) if n_valid else None
    mean_8gram_rate = (sum(leak_8gram_rates) / len(leak_8gram_rates)) if leak_8gram_rates else None
    max_8gram_rate = max(leak_8gram_rates) if leak_8gram_rates else None
    mean_5gram_rate = (sum(leak_5gram_rates) / len(leak_5gram_rates)) if leak_5gram_rates else None
    leakage_pass_lt_5pct = (
        mean_8gram_rate is not None
        and mean_8gram_rate < 0.05
        and frac_ledgers_with_8gram is not None
        and frac_ledgers_with_8gram < 0.05
    )

    def _stats(vals: list[float]) -> dict:
        if not vals:
            return {"n": 0, "mean": None, "median": None, "max": None}
        s = sorted(vals)
        mid = len(s) // 2
        med = s[mid] if len(s) % 2 == 1 else 0.5 * (s[mid - 1] + s[mid])
        return {
            "n": len(s),
            "mean": round(sum(s) / len(s), 6),
            "median": round(med, 6),
            "max": round(max(s), 6),
        }

    # Strictly prose-free receipt (zero copyrighted text!)
    receipt = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "inputs": {
            "extracted_files": [p.name for p in ext_files],
            "audit_files": [p.name for p in audit_files],
        },
        "merged_output": {
            "path": _safe_rel_path(merged_path),
            "sha256": merged_sha,
            "n_families": total_n,
            "n_valid_ledgers": n_valid,
            "duplicate_family_ids_resolved": sorted(set(duplicate_families)),
        },
        "extractor_balance": {
            "counts": dict(sorted(extractor_counts.items())),
            "by_split": {k: dict(sorted(v.items())) for k, v in sorted(extractor_by_split.items())},
            "by_genre": {k: dict(sorted(v.items())) for k, v in sorted(extractor_by_genre.items())},
            "is_50_50_balanced": balance_50_50,
        },
        "cross_family_audit_linkage": {
            "n_audited_total": len(audits_by_family),
            "n_unaudited_valid_families": len(unaudited_valid_families),
            "unaudited_valid_family_ids": sorted(unaudited_valid_families),
            "self_family_audit_violations": sorted(cross_family_audit_violations),
            "zero_self_family_audit_verified": len(cross_family_audit_violations) == 0,
        },
        "verbatim_8gram_leakage": {
            "n_valid_ledgers": n_valid,
            "n_ledgers_with_any_8gram_match": n_with_8gram,
            "fraction_ledgers_with_any_8gram_match": round(frac_ledgers_with_8gram, 6) if frac_ledgers_with_8gram is not None else None,
            "mean_8gram_overlap_rate": round(mean_8gram_rate, 6) if mean_8gram_rate is not None else None,
            "max_8gram_overlap_rate": round(max_8gram_rate, 6) if max_8gram_rate is not None else None,
            "mean_5gram_overlap_rate": round(mean_5gram_rate, 6) if mean_5gram_rate is not None else None,
            "passes_lt_5pct_criterion": leakage_pass_lt_5pct,
        },
        "omission_audit_all": {
            **_stats(all_omission_rates),
            "n_modality_inflation": all_modality_inflation_count,
            "n_polarity_or_binding_error": all_polarity_binding_error_count,
            "by_extractor": {k: _stats(v) for k, v in sorted(omission_by_extractor.items())},
            "by_genre": {k: _stats(v) for k, v in sorted(omission_by_genre.items())},
        },
        "gold_subset_30_omission_receipt": {
            "n_gold_30_flagged": len(gold_30_family_ids),
            "n_gold_30_audited": len(gold_30_audited_ids),
            "omission_rate_stats": _stats(gold_30_omission_rates),
            "n_gold_complete_zero_omission": len(gold_zero_omission_ids),
            "gold_complete_zero_omission_rate": round(len(gold_zero_omission_ids) / len(gold_30_audited_ids), 6) if gold_30_audited_ids else None,
            "n_modality_inflation": gold_modality_inflation_count,
            "n_polarity_or_binding_error": gold_polarity_binding_error_count,
            "gold_30_family_ids": sorted(gold_30_family_ids),
            "gold_complete_zero_omission_family_ids": sorted(gold_zero_omission_ids),
        },
    }

    receipt_path = Path(args.receipt_out) if args.receipt_out else (out_dir / "w3_ledger_audit_receipt.json")
    receipt_sha = _write_json(receipt_path, receipt)
    receipt["receipt_path"] = str(receipt_path)
    receipt["receipt_sha256"] = receipt_sha

    if args.strict:
        if not balance_50_50:
            raise AssertionError(f"Extractor balance check failed: {dict(extractor_counts)}")
        if cross_family_audit_violations:
            raise AssertionError(f"Self-family audit violations: {cross_family_audit_violations}")
        if not leakage_pass_lt_5pct:
            raise AssertionError(
                f"8-gram leakage >= 5%: frac={frac_ledgers_with_8gram}, mean_rate={mean_8gram_rate}"
            )
    return receipt


# ---------------------------------------------------------------------------
# Subcommand 2: pack-h2-blind
# ---------------------------------------------------------------------------

def cmd_pack_h2_blind(args: argparse.Namespace) -> dict:
    work_dir = Path(args.work_dir)
    source_map, source_file = _load_source_map(work_dir)
    gens = _load_w4_generations(work_dir / "w4")

    if not args.include_dev:
        gens = [g for g in gens if g.get("split") == "test"]

    bench_path = work_dir / "w1" / "mutation_bench_v2.jsonl"
    sentinels = _sample_h1_sentinels(bench_path, per_class=args.sentinels_per_class, seed=SEED)

    blind_items: list[dict] = []
    key_map: dict[str, dict] = {}
    missing_sources: list[str] = []

    for g in gens:
        fid = g["family_id"]
        if fid not in source_map:
            missing_sources.append(fid)
            continue
        item_id = _opaque_id("h2b", g["id"])
        # Arm label is strictly stripped from h2_blind_items.jsonl; generator is retained solely for
        # W5 cross-family judge routing (`CROSS_FAMILY_JUDGES`) and never shown in JUDGE_PROMPT.
        blind_items.append({
            "item_id": item_id,
            "family_id": fid,
            "generator": g["generator"],
            "is_sentinel": False,
            "sentinel_class": None,
            "source": source_map[fid]["source"],
            "candidate": g["output"],
        })
        key_map[item_id] = {
            "orig_id": g["id"],
            "family_id": fid,
            "genre": g.get("genre"),
            "split": g.get("split"),
            "is_gold_audit_30": bool(g.get("is_gold_audit_30", False)),
            "extractor_model": g.get("extractor_model"),
            "generator": g["generator"],
            "arm": g["arm"],
            "is_refusal": bool(g.get("is_refusal", False)),
            "is_sentinel": False,
            "sentinel_class": None,
        }

    if missing_sources:
        raise ValueError(f"Missing source passages for family_ids: {sorted(set(missing_sources))[:10]}")

    for s in sentinels:
        item_id = _opaque_id("h2s", s["id"])
        blind_items.append({
            "item_id": item_id,
            "family_id": s["source_family"],
            "generator": None,
            "is_sentinel": True,
            "sentinel_class": s["corruption_class"],
            "source": s["source"],
            "candidate": s["candidate"],
        })
        key_map[item_id] = {
            "orig_id": s["id"],
            "family_id": s["source_family"],
            "genre": s.get("genre"),
            "split": s.get("split"),
            "is_gold_audit_30": False,
            "extractor_model": None,
            "generator": None,
            "arm": None,
            "is_refusal": False,
            "is_sentinel": True,
            "sentinel_class": s["corruption_class"],
        }

    rng = random.Random(SEED)
    rng.shuffle(blind_items)

    w5_in_dir = work_dir / "w5_inputs"
    out_path = Path(args.out) if args.out else (w5_in_dir / "h2_blind_items.jsonl")
    key_path = out_path.with_name("h2_blind_key.json")

    out_sha = _write_jsonl(out_path, blind_items)
    key_payload = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "source_file": _safe_rel_path(source_file),
        "blind_items_path": _safe_rel_path(out_path),
        "blind_items_sha256": out_sha,
        "n_total": len(blind_items),
        "n_h2_items": len(gens),
        "n_sentinels": len(sentinels),
        "by_generator": dict(sorted(Counter(g["generator"] for g in gens).items())),
        "by_arm": dict(sorted(Counter(g["arm"] for g in gens).items())),
        "sentinels_by_class": dict(sorted(Counter(s["corruption_class"] for s in sentinels).items())),
        "arm_labels_stripped": all("arm" not in it for it in blind_items),
        "items": key_map,
    }
    key_sha = _write_json(key_path, key_payload)
    return {
        "subcommand": "pack-h2-blind",
        "out_path": _safe_rel_path(out_path),
        "out_sha256": out_sha,
        "key_path": str(key_path),
        "key_sha256": key_sha,
        "n_h2_items": len(gens),
        "n_sentinels": len(sentinels),
        "n_total": len(blind_items),
        "arm_labels_stripped": key_payload["arm_labels_stripped"],
    }


# ---------------------------------------------------------------------------
# Subcommand 3: pack-h2-panel
# ---------------------------------------------------------------------------

def cmd_pack_h2_panel(args: argparse.Namespace) -> dict:
    work_dir = Path(args.work_dir)
    fam_path = work_dir / "w1" / "h2_families_120.jsonl"
    if _resolve_jsonl(fam_path) is None:
        # Allow merged ledger file as equivalent source of the 120 human originals
        fam_path = work_dir / "w3" / "h2_ledgers_merged_120.jsonl"
    families = sorted(_read_jsonl(fam_path), key=lambda r: r["family_id"])
    gens = _load_w4_generations(work_dir / "w4")
    bench_path = work_dir / "w1" / "mutation_bench_v2.jsonl"

    rng = random.Random(SEED)
    docs: list[dict] = []

    # 1. 120 Human originals
    for fam in families:
        text = str(fam["source"]).strip()
        docs.append({
            "doc_id": f"h2_human__{fam['family_id']}",
            "source_id": fam["family_id"],
            "family_id": fam["family_id"],
            "domain": fam["genre"],
            "genre": fam["genre"],
            "variant": "human_original",
            "arm": "human_original",
            "label_ai": 0,
            "generator_model": "human",
            "is_permuted_control": False,
            "is_semantic_corruption_control": False,
            "split": fam["split"],
            "ood_domain_split": fam["split"],
            "text": text,
            "text_sha256": sha256_text(text),
        })

    # 2. 120 Sentence-permuted incoherence controls (matched doc_id + '__permuted' for W6!)
    for fam in families:
        perm_text = _derange_sentences(str(fam["source"]).strip(), rng)
        docs.append({
            "doc_id": f"h2_human__{fam['family_id']}__permuted",
            "source_id": fam["family_id"],
            "family_id": fam["family_id"],
            "domain": fam["genre"],
            "genre": fam["genre"],
            "variant": "human_permuted",
            "arm": "human_permuted",
            "label_ai": 0,
            "generator_model": "human",
            "is_permuted_control": True,
            "is_semantic_corruption_control": False,
            "split": fam["split"],
            "ood_domain_split": fam["split"],
            "text": perm_text,
            "text_sha256": sha256_text(perm_text),
        })

    # 3. All H2 revisions from w4_gen_*.jsonl
    n_revisions_included = 0
    n_revisions_empty_skipped = 0
    for g in gens:
        text = str(g.get("output") or "").strip()
        if not text:
            n_revisions_empty_skipped += 1
            continue
        docs.append({
            "doc_id": f"h2_rev__{g['id']}",
            "h2_gen_id": g["id"],
            "source_id": g["family_id"],
            "family_id": g["family_id"],
            "domain": g["genre"],
            "genre": g["genre"],
            "variant": g["arm"],
            "arm": g["arm"],
            "label_ai": 1,
            "generator_model": g["generator"],
            "generator": g["generator"],
            "is_refusal": bool(g.get("is_refusal", False)),
            "is_permuted_control": False,
            "is_semantic_corruption_control": False,
            "split": g["split"],
            "ood_domain_split": g["split"],
            "text": text,
            "text_sha256": sha256_text(text),
        })
        n_revisions_included += 1

    # 4. 240 H1 semantic-corruption controls (30 per controlled class x 8 classes = 240)
    h1_controls = _sample_h1_sentinels(
        bench_path,
        per_class=args.h1_controls_per_class,
        seed=SEED + 3,
        min_sentences=3,
    )
    for r in h1_controls:
        text = str(r["candidate"]).strip()
        docs.append({
            "doc_id": f"h1_corrupt__{r['id']}",
            "source_id": r["source_family"],
            "family_id": r["source_family"],
            "domain": r["genre"],
            "genre": r["genre"],
            "variant": f"h1_corrupt_{r['corruption_class']}",
            "arm": f"h1_corrupt_{r['corruption_class']}",
            "corruption_class": r["corruption_class"],
            "label_ai": None,
            "generator_model": "h1_mutator",
            "is_permuted_control": False,
            "is_semantic_corruption_control": True,
            "split": r["split"],
            "ood_domain_split": r["split"],
            "text": text,
            "text_sha256": sha256_text(text),
        })

    out_path = Path(args.out) if args.out else (work_dir / "h2_panel_docs.jsonl")
    out_sha = _write_jsonl(out_path, docs)

    manifest = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "out_path": _safe_rel_path(out_path),
        "out_sha256": out_sha,
        "n_total_docs": len(docs),
        "n_human_originals": len(families),
        "n_permuted_controls": len(families),
        "n_h2_revisions": n_revisions_included,
        "n_h2_revisions_empty_skipped": n_revisions_empty_skipped,
        "n_h1_semantic_corruption_controls": len(h1_controls),
        "h1_controls_by_class": dict(sorted(Counter(r["corruption_class"] for r in h1_controls).items())),
    }
    manifest_path = out_path.with_name("h2_panel_manifest.json")
    _write_json(manifest_path, manifest)
    manifest["manifest_path"] = str(manifest_path)
    return manifest


# ---------------------------------------------------------------------------
# Subcommand 4: pack-h4-blind
# ---------------------------------------------------------------------------

def cmd_pack_h4_blind(args: argparse.Namespace) -> dict:
    work_dir = Path(args.work_dir)
    source_map, source_file = _load_source_map(work_dir)
    w7_sel_path = work_dir / "w7" / "w7_3_selected_policies.jsonl"
    selected = _read_jsonl(w7_sel_path)

    # Identify exact H4 families & generators from W7 selected policies (or is_h4_slice_40)
    h4_fams = sorted({r["family_id"] for r in selected})
    h4_gens = sorted({r["generator"] for r in selected})
    if not h4_fams:
        raise ValueError(f"No records found in {w7_sel_path}")

    # Load greedy S0 (A0_ordinary_baseline from W4 for the exact H4 families & generators)
    w4_gens = _load_w4_generations(work_dir / "w4")
    s0_rows: list[dict] = []
    h4_fam_set = set(h4_fams)
    h4_gen_set = set(h4_gens)
    for g in w4_gens:
        if g["family_id"] in h4_fam_set and g["generator"] in h4_gen_set and g["arm"] == "A0_ordinary_baseline":
            s0_rows.append({
                "id": f"h4_s0__{g['id']}",
                "orig_w4_id": g["id"],
                "family_id": g["family_id"],
                "genre": g.get("genre"),
                "generator": g["generator"],
                "arm": "A0_ordinary_baseline",
                "policy": "S0_A0_greedy",
                "abstained": False,
                "is_refusal": bool(g.get("is_refusal", False)),
                "output": g["output"],
                "overlap_5gram": g.get("overlap_5gram"),
            })

    # Sample 40 seeded H1 sentinels (5 per controlled class x 8 = 40; avoid H2 sentinels if key exists)
    exclude_ids: set[str] = set()
    h2_key_path = work_dir / "w5_inputs" / "h2_blind_key.json"
    if h2_key_path.is_file():
        h2_key = json.loads(h2_key_path.read_text(encoding="utf-8"))
        exclude_ids = {
            v["orig_id"] for v in (h2_key.get("items") or {}).values() if v.get("is_sentinel")
        }
    bench_path = work_dir / "w1" / "mutation_bench_v2.jsonl"
    sentinels = _sample_h1_sentinels(
        bench_path,
        per_class=args.sentinels_per_class,
        seed=SEED + 4,
        exclude_ids=exclude_ids,
    )

    blind_items: list[dict] = []
    key_map: dict[str, dict] = {}
    abstained_entries: list[dict] = []

    all_policy_rows = s0_rows + selected
    for row in all_policy_rows:
        fid = row["family_id"]
        if fid not in source_map:
            raise ValueError(f"Missing source passage for H4 family_id: {fid}")
        policy = row["policy"]
        gen = row["generator"]
        is_abstained = bool(row.get("abstained", False))
        if is_abstained and not args.include_abstained:
            abstained_entries.append({
                "family_id": fid,
                "generator": gen,
                "policy": policy,
                "arm": row.get("arm"),
                "abstained": True,
            })
            continue
        raw_key = f"{policy}__{fid}__{gen}__{row.get('id', 'sel')}"
        item_id = _opaque_id("h4b", raw_key)
        blind_items.append({
            "item_id": item_id,
            "family_id": fid,
            "generator": gen,
            "is_sentinel": False,
            "sentinel_class": None,
            "source": source_map[fid]["source"],
            "candidate": row["output"],
        })
        key_map[item_id] = {
            "orig_id": row.get("id", raw_key),
            "family_id": fid,
            "genre": source_map[fid].get("genre"),
            "generator": gen,
            "policy": policy,
            "arm": row.get("arm"),
            "seed": row.get("seed"),
            "abstained": is_abstained,
            "is_refusal": bool(row.get("is_refusal", False)),
            "is_sentinel": False,
            "sentinel_class": None,
        }

    for s in sentinels:
        item_id = _opaque_id("h4s", s["id"])
        blind_items.append({
            "item_id": item_id,
            "family_id": s["source_family"],
            "generator": None,
            "is_sentinel": True,
            "sentinel_class": s["corruption_class"],
            "source": s["source"],
            "candidate": s["candidate"],
        })
        key_map[item_id] = {
            "orig_id": s["id"],
            "family_id": s["source_family"],
            "genre": s.get("genre"),
            "generator": None,
            "policy": None,
            "arm": None,
            "seed": None,
            "abstained": False,
            "is_refusal": False,
            "is_sentinel": True,
            "sentinel_class": s["corruption_class"],
        }

    rng = random.Random(SEED + 4)
    rng.shuffle(blind_items)

    w5_in_dir = work_dir / "w5_inputs"
    out_path = Path(args.out) if args.out else (w5_in_dir / "h4_blind_items.jsonl")
    key_path = out_path.with_name("h4_blind_key.json")
    out_sha = _write_jsonl(out_path, blind_items)

    key_payload = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "source_file": _safe_rel_path(source_file),
        "blind_items_path": _safe_rel_path(out_path),
        "blind_items_sha256": out_sha,
        "n_h4_families": len(h4_fams),
        "h4_generators": h4_gens,
        "n_s0_items": len(s0_rows),
        "n_w7_selected_rows": len(selected),
        "n_abstained_skipped": len(abstained_entries),
        "n_sentinels": len(sentinels),
        "n_total_blind_items": len(blind_items),
        "by_policy_packed": dict(sorted(Counter(v["policy"] for v in key_map.values() if v["policy"]).items())),
        "sentinels_by_class": dict(sorted(Counter(s["corruption_class"] for s in sentinels).items())),
        "labels_stripped": all("arm" not in it and "policy" not in it for it in blind_items),
        "abstained_entries": abstained_entries,
        "items": key_map,
    }
    key_sha = _write_json(key_path, key_payload)
    return {
        "subcommand": "pack-h4-blind",
        "out_path": _safe_rel_path(out_path),
        "out_sha256": out_sha,
        "key_path": str(key_path),
        "key_sha256": key_sha,
        "n_h4_families": len(h4_fams),
        "n_s0_items": len(s0_rows),
        "n_abstained_skipped": len(abstained_entries),
        "n_sentinels": len(sentinels),
        "n_total_blind_items": len(blind_items),
        "labels_stripped": key_payload["labels_stripped"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 2 ledger merger, blind-item packer (H2 & H4), and H2-panel builder for W6."
    )
    parser.add_argument(
        "--work-dir",
        default=str(REPO_ROOT / "results" / "phase2" / "work"),
        help="Working directory containing w1/, w3/, w4/, w7/ outputs.",
    )
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "results" / "phase2"),
        help="Committed results directory for prose-free receipts.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_merge = sub.add_parser("merge-ledgers", help="Merge W3 extracted ledgers + cross-family audits and emit receipt.")
    p_merge.add_argument("--merged-out", default=None, help="Override path for h2_ledgers_merged_120.jsonl.")
    p_merge.add_argument("--receipt-out", default=None, help="Override path for w3_ledger_audit_receipt.json.")
    p_merge.add_argument("--strict", action="store_true", help="Exit nonzero if 50/50 balance, cross-family audit, or <5%% leakage fails.")
    p_merge.set_defaults(func=cmd_merge_ledgers)

    p_h2 = sub.add_parser("pack-h2-blind", help="Pack anonymized H2 blind evaluation items + 120 H1 sentinels.")
    p_h2.add_argument("--out", default=None, help="Override path for h2_blind_items.jsonl.")
    p_h2.add_argument("--sentinels-per-class", type=int, default=15, help="Sentinels per controlled H1 class (default 15 x 8 = 120).")
    p_h2.add_argument("--include-dev", action="store_true", help="Also include dev-split families (default: test-only 80 families).")
    p_h2.set_defaults(func=cmd_pack_h2_blind)

    p_panel = sub.add_parser("pack-h2-panel", help="Pack H2 revisions, human originals, permuted & H1 controls for W6.")
    p_panel.add_argument("--out", default=None, help="Override path for h2_panel_docs.jsonl.")
    p_panel.add_argument("--h1-controls-per-class", type=int, default=30, help="H1 semantic-corruption controls per class (default 30 x 8 = 240).")
    p_panel.set_defaults(func=cmd_pack_h2_panel)

    p_h4 = sub.add_parser("pack-h4-blind", help="Pack anonymized H4 selected policies + S0 + 40 H1 sentinels.")
    p_h4.add_argument("--out", default=None, help="Override path for h4_blind_items.jsonl.")
    p_h4.add_argument("--sentinels-per-class", type=int, default=5, help="Sentinels per controlled H1 class (default 5 x 8 = 40).")
    p_h4.add_argument("--include-abstained", action="store_true", help="Include abstained rows (default: skip abstained copies, log in key).")
    p_h4.set_defaults(func=cmd_pack_h4_blind)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    result = args.func(args)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
