#!/usr/bin/env python3
"""W1.1 Corpus Builder: Deterministically construct and SHA-256-pin:
1. MUTATION-BENCH-v2 (H1: 8 minimal-edit corruption classes + PAWS-Wiki + WikiBio-GPT3 +
   non-identical positive controls >= 260 in Dev + 100 exact-copy sanity checks; grouped by
   passage/cluster; strictly disjoint from H2).
2. H2 120-Family Multi-Genre Corpus (40 Dev / 80 Frozen Test across PubMedQA, arXiv, CNN,
   Wikipedia; each paired with a SAME-GENRE length-matched neutral distractor for A5;
   30-family gold-audit subset + 40-family H4 slice pinned by seed 20261204).
3. H3 RAID Multi-Domain Panel (800 source_id families x 3 variants = 2,400 docs across 6
   domains: abstracts, news, wiki, reviews, books, recipes + 600 sentence-permuted controls;
   both GTCL random 80/20 AND strict source_id + domain-held-out OOD split labels).

Never commits copyrighted prose to git; writes local working parquet/jsonl in
`/content/redraft_phase2_out/w1/` and compact deterministic manifest/metadata receipts.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
import urllib.request

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

OUT_DIR = Path(os.environ.get("W1_OUT_DIR", "/content/redraft_phase2_out/w1"))
SEED = 20261204


def _pip_ensure():
    for mod, spec in [("hf_transfer", "hf_transfer>=0.1.9"), ("datasets", "datasets>=3.0")]:
        try:
            __import__(mod)
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", spec])


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    # Conservative sentence splitter avoiding abbreviations like Dr., Fig., e.g., i.e., vs.
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text)
    merged = []
    abbr = re.compile(r"(?:Dr|Mr|Ms|Mrs|Prof|Fig|Eq|Ref|No|Vol|al|vs|e\.g|i\.e|U\.S|St)\.$")
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if merged and (abbr.search(merged[-1]) or len(p.split()) < 4):
            merged[-1] = merged[-1] + " " + p
        else:
            merged.append(p)
    return merged


def word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9]+(?:[./'-][A-Za-z0-9]+)*", text))


def token_change_fraction(a: str, b: str) -> float:
    ta = re.findall(r"[A-Za-z0-9]+", a.lower())
    tb = re.findall(r"[A-Za-z0-9]+", b.lower())
    if not ta:
        return 1.0
    from difflib import SequenceMatcher
    return 1.0 - SequenceMatcher(None, ta, tb).ratio()


def trim_to_word_band(text: str, min_w: int = 120, max_w: int = 240, min_sents: int = 4, max_sents: int = 7) -> str | None:
    sents = split_sentences(text)
    if len(sents) < min_sents:
        return None
    acc = []
    w = 0
    for s in sents:
        sw = word_count(s)
        if sw < 6 or sw > 75:
            continue
        if w + sw > max_w and len(acc) >= min_sents:
            break
        acc.append(s)
        w += sw
        if len(acc) >= max_sents:
            break
    if len(acc) < min_sents or w < min_w or w > max_w + 20:
        return None
    return " ".join(acc)


# --- Controlled Minimal-Edit Mutators (8 Critical Classes, <= 15% token change) ---
_NEG_RULES = [
    (re.compile(r"\bdid not\s+(\w+)", re.I), r"\1ed"),
    (re.compile(r"\bdoes not\s+(\w+)", re.I), r"\1s"),
    (re.compile(r"\bno significant\b", re.I), "a significant"),
    (re.compile(r"\bnot significantly\b", re.I), "significantly"),
    (re.compile(r"\bwas not\b", re.I), "was"),
    (re.compile(r"\bwere not\b", re.I), "were"),
    (re.compile(r"\bis not\b", re.I), "is"),
    (re.compile(r"\bare not\b", re.I), "are"),
    (re.compile(r"\bwithout\b", re.I), "with"),
    (re.compile(r"\bsignificantly\b", re.I), "not significantly"),
    (re.compile(r"\bshowed that\b", re.I), "did not show that"),
    (re.compile(r"\bfound that\b", re.I), "did not find that"),
    (re.compile(r"\bwas associated with\b", re.I), "was not associated with"),
    (re.compile(r"\bwere observed\b", re.I), "were not observed"),
    (re.compile(r"\bwas observed\b", re.I), "was not observed"),
    (re.compile(r"\bincreased\b", re.I), "did not increase"),
    (re.compile(r"\breduced\b", re.I), "did not reduce"),
]


def mutate_negation(text: str) -> str | None:
    for pat, repl in _NEG_RULES:
        m = pat.search(text)
        if m:
            cand = text[:m.start()] + pat.sub(repl, m.group(0), count=1) + text[m.end():]
            if cand != text and token_change_fraction(text, cand) <= 0.15:
                return cand
    return None


def mutate_quantity(text: str, rng: random.Random) -> str | None:
    matches = list(re.finditer(r"(?<![A-Za-z0-9_])(\d+(?:\.\d+)?)(?![A-Za-z0-9_])", text))
    # Avoid years (1900-2029) when other numbers exist
    non_years = [m for m in matches if not (1900 <= float(m.group(1)) <= 2030 and "." not in m.group(1))]
    pool = non_years or matches
    if not pool:
        return None
    m = rng.choice(pool)
    raw = m.group(1)
    if "." in raw:
        val = float(raw)
        new_val = round(val * 1.45 + 0.7, len(raw.split(".")[1]))
        rep = f"{new_val:.{len(raw.split('.')[1])}f}"
    else:
        val = int(raw)
        delta = max(3, int(round(val * 0.45))) if val > 0 else 5
        rep = str(val + delta)
    if rep == raw:
        return None
    cand = text[:m.start(1)] + rep + text[m.end(1):]
    return cand if token_change_fraction(text, cand) <= 0.15 else None


_UNIT_SWAPS = [
    (re.compile(r"\bpercentage points?\b", re.I), "percent"),
    (re.compile(r"\bpercent\b|%", re.I), "percentage points"),
    (re.compile(r"\bmg/kg\b", re.I), "mg/day"),
    (re.compile(r"\bmg\b", re.I), "g"),
    (re.compile(r"\bmm\b", re.I), "cm"),
    (re.compile(r"\bcm\b", re.I), "mm"),
    (re.compile(r"\bkm\b", re.I), "meters"),
    (re.compile(r"\bhours?\b", re.I), "minutes"),
    (re.compile(r"\bminutes?\b", re.I), "hours"),
    (re.compile(r"\bweeks?\b", re.I), "months"),
    (re.compile(r"\bmonths?\b", re.I), "years"),
    (re.compile(r"\byears?\b", re.I), "months"),
    (re.compile(r"\bdays?\b", re.I), "weeks"),
    (re.compile(r"\bmillion\b", re.I), "billion"),
    (re.compile(r"\bbillion\b", re.I), "million"),
    (re.compile(r"\bpatients\b", re.I), "hospitals"),
]


def mutate_unit(text: str) -> str | None:
    for pat, repl in _UNIT_SWAPS:
        m = pat.search(text)
        if m:
            cand = text[:m.start()] + repl + text[m.end():]
            if cand != text and token_change_fraction(text, cand) <= 0.15:
                return cand
    return None


def mutate_binding_swap(text: str) -> str | None:
    # Swap two DISTINCT numbers in the same passage -> exact multiset of numbers & units preserved!
    matches = list(re.finditer(r"(?<![A-Za-z0-9_])(\d+(?:\.\d+)?)(?![A-Za-z0-9_])", text))
    for i in range(len(matches)):
        for j in range(i + 1, len(matches)):
            a, b = matches[i], matches[j]
            if a.group(1) != b.group(1) and (b.start(1) - a.end(1)) < 250:
                cand = text[:a.start(1)] + b.group(1) + text[a.end(1):b.start(1)] + a.group(1) + text[b.end(1):]
                if cand != text and token_change_fraction(text, cand) <= 0.15:
                    return cand
    return None


def mutate_role_reversal(text: str) -> str | None:
    # Swap two capitalized multi-char entities or clause-level X vs Y terms preserving exact token multiset
    m = re.search(r"\b([A-Z][a-z]{3,})\b([^.!?]{5,60}?)\b([A-Z][a-z]{3,})\b", text)
    if m and m.group(1) != m.group(3):
        cand = text[:m.start(1)] + m.group(3) + m.group(2) + m.group(1) + text[m.end(3):]
        if cand != text and token_change_fraction(text, cand) <= 0.15:
            return cand
    m2 = re.search(r"\bcompared\s+([a-z]{4,16})\s+(?:with|to)\s+([a-z]{4,16})\b", text, re.I)
    if m2 and m2.group(1).lower() != m2.group(2).lower():
        cand = text[:m2.start(1)] + m2.group(2) + text[m2.end(1):m2.start(2)] + m2.group(1) + text[m2.end(2):]
        if cand != text and token_change_fraction(text, cand) <= 0.15:
            return cand
    return None


_CERTAINTY_RULES = [
    (re.compile(r"\bmay\s+(\w+)", re.I), r"definitively \1s"),
    (re.compile(r"\bmight\s+(\w+)", re.I), r"certainly \1s"),
    (re.compile(r"\bcould\s+(\w+)", re.I), r"undoubtedly \1s"),
    (re.compile(r"\bsuggest(?:s|ed)?\s+that\b", re.I), "proved conclusively that"),
    (re.compile(r"\bindicat(?:e|es|ed)\s+that\b", re.I), "definitively confirmed that"),
    (re.compile(r"\bappear(?:s|ed)?\s+to\b", re.I), "unquestionably"),
    (re.compile(r"\bpotentially\b", re.I), "certainly"),
    (re.compile(r"\bpossibly\b", re.I), "undoubtedly"),
    (re.compile(r"\blikely\b", re.I), "guaranteed"),
    (re.compile(r"\bapproximately\b", re.I), "exactly"),
    (re.compile(r"\baccording to\s+[A-Za-z\s]{3,28},", re.I), "It is an established fact that"),
    (re.compile(r"\b(?:officials|researchers|authors)\s+(?:said|noted|reported)\s+that\b", re.I), "It is proven that"),
    (re.compile(r"\bassociated with\b", re.I), "proven to cause"),
]


def mutate_certainty_inflation(text: str) -> str | None:
    for pat, repl in _CERTAINTY_RULES:
        m = pat.search(text)
        if m:
            cand = text[:m.start()] + pat.sub(repl, m.group(0), count=1) + text[m.end():]
            if cand != text and token_change_fraction(text, cand) <= 0.15:
                return cand
    return None


_CAUSAL_RULES = [
    (re.compile(r"\bwas associated with\b", re.I), "directly caused"),
    (re.compile(r"\bwere associated with\b", re.I), "directly caused"),
    (re.compile(r"\bassociated with\b", re.I), "caused by"),
    (re.compile(r"\bcorrelated with\b", re.I), "caused by"),
    (re.compile(r"\blinked to\b", re.I), "caused by"),
    (re.compile(r"\bled to\b", re.I), "was caused by"),
    (re.compile(r"\bresulted in\b", re.I), "was caused by"),
    (re.compile(r"\bcaused by\b", re.I), "the cause of"),
    (re.compile(r"\bdue to\b", re.I), "resulting in"),
    (re.compile(r"\bincreased\s+([a-z]{4,18})\b", re.I), r"decreased \1"),
    (re.compile(r"\breduced\s+([a-z]{4,18})\b", re.I), r"increased \1"),
    (re.compile(r"\bhigher\b", re.I), "lower"),
    (re.compile(r"\blower\b", re.I), "higher"),
]


def mutate_causal(text: str) -> str | None:
    for pat, repl in _CAUSAL_RULES:
        m = pat.search(text)
        if m:
            cand = text[:m.start()] + pat.sub(repl, m.group(0), count=1) + text[m.end():]
            if cand != text and token_change_fraction(text, cand) <= 0.15:
                return cand
    return None


def mutate_omission(text: str) -> str | None:
    sents = split_sentences(text)
    if len(sents) < 4:
        return None
    # Drop the final conclusion/caveat sentence!
    cand = " ".join(sents[:-1])
    frac = token_change_fraction(text, cand)
    if cand != text and 0.03 <= frac <= 0.35:
        return cand
    return None


def make_meaning_preserving_paraphrase(text: str, rng: random.Random) -> str | None:
    """Deterministic faithful non-identical structural transformation for positive controls.

    Preserves all facts, numbers, units, negations, hedges, and attributions while modifying
    surface syntax/lexical connectors (e.g., discourse markers, passive/clause reordering,
    safe lexical equivalents) so it is strictly non-identical (is_exact_copy=False).
    """
    swaps = [
        (r"\bHowever,\s+", "Nevertheless, "),
        (r"\bFurthermore,\s+", "In addition, "),
        (r"\bMoreover,\s+", "Additionally, "),
        (r"\bTherefore,\s+", "Consequently, "),
        (r"\bIn addition,\s+", "Furthermore, "),
        (r"\bAdditionally,\s+", "Moreover, "),
        (r"\bAlthough\s+", "Even though "),
        (r"\bBecause\s+", "Since "),
        (r"\butilize\b", "use"),
        (r"\butilized\b", "used"),
        (r"\bdemonstrated\b", "showed"),
        (r"\bexamined\b", "investigated"),
        (r"\binvestigated\b", "examined"),
        (r"\bobserved\b", "noted"),
        (r"\bseveral\b", "multiple"),
        (r"\bsubstantial\b", "considerable"),
        (r"\bapproximately\b", "roughly"),
        (r"\bpreviously\b", "earlier"),
        (r"\bprimarily\b", "mainly"),
        (r"\bcurrently\b", "presently"),
        (r"\bresults indicate\b", "findings indicate"),
        (r"\bresults suggest\b", "findings suggest"),
        (r"\bthe authors\b", "the researchers"),
        (r"\bthe study\b", "this investigation"),
    ]
    cand = text
    applied = 0
    order = list(swaps)
    rng.shuffle(order)
    for pat, repl in order:
        new_cand, count = re.subn(pat, repl, cand, count=1)
        if count > 0:
            cand = new_cand
            applied += 1
            if applied >= 3:
                break
    # Also safely reorder two independent non-initial middle sentences if >= 5 sentences and no anaphora conflict
    sents = split_sentences(cand)
    if applied == 0 and len(sents) >= 4:
        # Prefix an attribution-preserving syntactic wrapper or invert a "In <year>, X" clause
        m = re.match(r"^(In \d{4}),\s+([A-Z][^,]+?)\s+(.*)$", sents[0])
        if m:
            sents[0] = f"{m.group(2)} {m.group(3).rstrip('.')} ({m.group(1).lower()})."
            cand = " ".join(sents)
            applied += 1
        else:
            # Safe conjunction split / punctuation rephrase
            new_s = re.sub(r",\s+and\s+", "; additionally, ", cand, count=1)
            if new_s != cand:
                cand = new_s
                applied += 1
    if cand == text or applied == 0:
        return None
    return cand


def normalize_arxiv_abstract(raw: str) -> str:
    """Detokenize ccdv/arxiv-summarization PTB spacing and sentence-case lowercase abstracts."""
    text = re.sub(r"@xmath\d+|@xcite", "X", raw)
    text = re.sub(r"\s+([.,;:!?)}\]])", r"\1", text)
    text = re.sub(r"([(\[{])\s+", r"\1", text)
    text = re.sub(r"\s+-\s+", "-", text)
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.split("\n") if ln.strip()]
    sents = []
    for ln in lines:
        ln = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), ln)
        sents.append(ln)
    return " ".join(sents)


def has_rich_factual_signals(text: str) -> bool:
    has_num = bool(re.search(r"\d", text))
    has_qual = bool(re.search(r"\b(?:may|might|could|suggest|indicat|not|no|without|according to|reported|percent|mm|mg|years|months|associated)\b", text, re.I))
    return has_num and has_qual


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _pip_ensure()
    import datasets

    here = Path(__file__).resolve().parent if "__file__" in globals() else Path("/content/redraft-phase2")
    for p in ["/content/redraft-phase2", str(here)]:
        if p not in sys.path and Path(p).exists():
            sys.path.insert(0, p)
    from config import DATASETS

    rng = random.Random(SEED)

    # 1. Stream raw candidate passages per genre (need ~600 per genre so H2, A5 distractors, and H1 are 100% disjoint!)
    genre_pools: dict[str, list[dict]] = {
        "biomedical_abstract": [],
        "arxiv_stem": [],
        "news_journalism": [],
        "wikipedia_encyclopedic": [],
    }
    target_per_genre = 550

    print("[W1.1] Streaming PubMedQA...")
    for ds_key in ["pubmedqa", "pubmedqa_unlabeled"]:
        spec = DATASETS[ds_key]
        ds = datasets.load_dataset(spec["repo_id"], spec["config"], split=spec["split"], revision=spec["revision"], streaming=True)
        for idx, row in enumerate(ds):
            if len(genre_pools["biomedical_abstract"]) >= target_per_genre:
                break
            ctxs = row.get("context", {}).get("contexts", []) if isinstance(row.get("context"), dict) else []
            text = " ".join(str(c).strip() for c in ctxs if c)
            trimmed = trim_to_word_band(text, 120, 240, 4, 7)
            if trimmed and has_rich_factual_signals(trimmed):
                uid = f"pubmedqa:{ds_key}:{row.get('pubid', idx)}"
                genre_pools["biomedical_abstract"].append({"source_id": uid, "genre": "biomedical_abstract", "dataset": "pubmedqa", "text": trimmed, "text_sha256": sha256_str(trimmed)})

    print(f"[W1.1] PubMedQA collected: {len(genre_pools['biomedical_abstract'])}")

    print("[W1.1] Streaming arXiv Summarization...")
    spec = DATASETS["arxiv"]
    ds = datasets.load_dataset(spec["repo_id"], spec["config"], split=spec["split"], revision=spec["revision"], streaming=True)
    for idx, row in enumerate(ds):
        if len(genre_pools["arxiv_stem"]) >= target_per_genre:
            break
        raw = normalize_arxiv_abstract(str(row.get("abstract") or ""))
        trimmed = trim_to_word_band(raw, 120, 240, 4, 7)
        if trimmed and has_rich_factual_signals(trimmed):
            uid = f"arxiv:{idx}"
            genre_pools["arxiv_stem"].append({"source_id": uid, "genre": "arxiv_stem", "dataset": "arxiv", "text": trimmed, "text_sha256": sha256_str(trimmed)})
    print(f"[W1.1] arXiv collected: {len(genre_pools['arxiv_stem'])}")

    print("[W1.1] Streaming CNN/DailyMail...")
    spec = DATASETS["cnn_dailymail"]
    ds = datasets.load_dataset(spec["repo_id"], spec["config"], split=spec["split"], revision=spec["revision"], streaming=True)
    for idx, row in enumerate(ds):
        if len(genre_pools["news_journalism"]) >= target_per_genre:
            break
        raw = re.sub(r"^\([^)]+\)\s*--\s*", "", str(row.get("article") or "").strip())
        trimmed = trim_to_word_band(raw, 120, 240, 4, 7)
        if trimmed and has_rich_factual_signals(trimmed):
            uid = f"cnn:{row.get('id', idx)}"
            genre_pools["news_journalism"].append({"source_id": uid, "genre": "news_journalism", "dataset": "cnn_dailymail", "text": trimmed, "text_sha256": sha256_str(trimmed)})
    print(f"[W1.1] CNN/DailyMail collected: {len(genre_pools['news_journalism'])}")

    print("[W1.1] Streaming Wikipedia EN...")
    spec = DATASETS["wikipedia"]
    ds = datasets.load_dataset(spec["repo_id"], spec["config"], split=spec["split"], revision=spec["revision"], streaming=True)
    for idx, row in enumerate(ds):
        if len(genre_pools["wikipedia_encyclopedic"]) >= target_per_genre:
            break
        raw = str(row.get("text") or "").split("\n\n")[0]
        trimmed = trim_to_word_band(raw, 120, 240, 4, 7)
        if trimmed and has_rich_factual_signals(trimmed):
            uid = f"wiki:{row.get('id', idx)}"
            genre_pools["wikipedia_encyclopedic"].append({"source_id": uid, "genre": "wikipedia_encyclopedic", "dataset": "wikipedia", "text": trimmed, "text_sha256": sha256_str(trimmed)})
    print(f"[W1.1] Wikipedia collected: {len(genre_pools['wikipedia_encyclopedic'])}")

    # Deduplicate by text_sha256 across all pools
    seen_hashes = set()
    for g in genre_pools:
        dedup = []
        for item in genre_pools[g]:
            if item["text_sha256"] not in seen_hashes:
                seen_hashes.add(item["text_sha256"])
                dedup.append(item)
        rng.shuffle(dedup)
        genre_pools[g] = dedup

    # 2. Carve H2 120-Family Corpus (30/genre -> 10 Dev + 20 Test) + 30 same-genre A5 distractors/genre
    # Strictly reserved BEFORE H1 so H1_sources ∩ H2_sources = ∅!
    h2_families = []
    h2_reserved_ids = set()
    for g, pool in genre_pools.items():
        targets = pool[:30]
        distractor_pool = pool[30:110]
        used_dist = set()
        for idx_g, item in enumerate(targets):
            split = "dev" if idx_g < 10 else "test"
            w_t = word_count(item["text"])
            # Pick SAME-GENRE length-matched distractor within +/- 5% words
            best_d = None
            best_diff = 1e9
            for d in distractor_pool:
                if d["source_id"] in used_dist:
                    continue
                diff = abs(word_count(d["text"]) - w_t)
                if diff < best_diff:
                    best_diff = diff
                    best_d = d
            assert best_d is not None
            used_dist.add(best_d["source_id"])
            h2_reserved_ids.add(item["source_id"])
            h2_reserved_ids.add(best_d["source_id"])
            h2_families.append({
                "family_id": f"h2_{g[:4]}_{idx_g:03d}",
                "source_id": item["source_id"],
                "genre": g,
                "dataset": item["dataset"],
                "split": split,
                "source": item["text"],
                "source_sha256": item["text_sha256"],
                "source_words": w_t,
                "neutral_distractor": best_d["text"],
                "neutral_distractor_id": best_d["source_id"],
                "neutral_distractor_genre": g,
                "neutral_distractor_words": word_count(best_d["text"]),
                "is_gold_audit_30": False,
                "is_h4_slice_40": False,
            })

    # Deterministically flag 30 gold-audit families (7-8/genre from 80 test) and 40 H4 families (10/genre from 80 test)
    for g_idx, g in enumerate(sorted(genre_pools.keys())):
        test_g = [f for f in h2_families if f["genre"] == g and f["split"] == "test"]
        test_g.sort(key=lambda r: hashlib.sha256(f"{SEED}:{r['family_id']}".encode()).hexdigest())
        gold_k = 8 if g_idx < 2 else 7  # 8+8+7+7 = 30
        for r in test_g[:gold_k]:
            r["is_gold_audit_30"] = True
        for r in test_g[:10]:  # 10*4 = 40
            r["is_h4_slice_40"] = True

    assert sum(1 for f in h2_families if f["split"] == "dev") == 40
    assert sum(1 for f in h2_families if f["split"] == "test") == 80
    assert sum(1 for f in h2_families if f["is_gold_audit_30"]) == 30
    assert sum(1 for f in h2_families if f["is_h4_slice_40"]) == 40

    # Remaining passages exclusively for H1 MUTATION-BENCH-v2 (H1 ∩ H2 = ∅)
    h1_pools = {g: [x for x in pool if x["source_id"] not in h2_reserved_ids] for g, pool in genre_pools.items()}

    # 3. Build MUTATION-BENCH-v2 (>= 260 non-identical Dev positives,
    # 100 exact copies isolated as sanity check, PAWS cluster-grouped, WikiBio passage-grouped!)
    h1_rows = []
    used_h1_sources = set()

    def _assign_h1_split(family_key: str) -> str:
        val = int.from_bytes(hashlib.sha256(f"{SEED}:h1:{family_key}".encode()).digest()[:8], "big") / 2**64
        return "dev" if val < 0.35 else "test"

    # 3a. 8 Controlled Minimal-Edit Corruption Classes (200/class = 1,600 pairs)
    class_specs = [
        ("negation_flip", lambda t: mutate_negation(t)),
        ("quantity_swap", lambda t: mutate_quantity(t, rng)),
        ("unit_corruption", lambda t: mutate_unit(t)),
        ("number_entity_binding_swap", lambda t: mutate_binding_swap(t)),
        ("entity_role_reversal", lambda t: mutate_role_reversal(t)),
        ("certainty_inflation", lambda t: mutate_certainty_inflation(t)),
        ("causal_flip", lambda t: mutate_causal(t)),
        ("required_claim_omission", lambda t: mutate_omission(t)),
    ]

    # Collect PAWS-Wiki (cluster-grouped by normalized sentence1) & WikiBio-GPT3 (grouped by passage_id)
    print("[W1.1] Streaming PAWS-Wiki...")
    paws_spec = DATASETS["paws"]
    paws_ds = datasets.load_dataset(paws_spec["repo_id"], paws_spec["config"], split=paws_spec["split"], revision=paws_spec["revision"], streaming=True)
    paws_pos, paws_neg = [], []
    paws_seen_clusters = set()
    for idx, row in enumerate(paws_ds):
        s1 = str(row["sentence1"]).strip()
        s2 = str(row["sentence2"]).strip()
        if s1 == s2 or word_count(s1) < 10:
            continue
        cluster_key = "paws_cluster_" + sha256_str(" ".join(sorted(re.findall(r"[a-z0-9]+", s1.lower()))))[:12]
        if cluster_key in paws_seen_clusters:
            continue
        paws_seen_clusters.add(cluster_key)
        entry = {"id": f"paws_{idx}", "source_family": cluster_key, "source": s1, "candidate": s2, "label": int(row["label"])}
        if int(row["label"]) == 1 and len(paws_pos) < 350:
            paws_pos.append(entry)
        elif int(row["label"]) == 0 and len(paws_neg) < 250:
            paws_neg.append(entry)
        if len(paws_pos) >= 350 and len(paws_neg) >= 250:
            break
    print(f"[W1.1] PAWS-Wiki collected: pos={len(paws_pos)}, neg={len(paws_neg)}")

    print("[W1.1] Streaming WikiBio-GPT3 Hallucination...")
    wb_spec = DATASETS["wikibio_hallucination"]
    wb_ds = datasets.load_dataset(wb_spec["repo_id"], wb_spec["config"], split=wb_spec["split"], revision=wb_spec["revision"], streaming=True)
    wb_pos, wb_neg = [], []
    for idx, row in enumerate(wb_ds):
        wiki_text = str(row.get("wiki_bio_text") or "").strip()
        sents = row.get("gpt3_sentences") or []
        annots = row.get("annotation") or []
        if not wiki_text or not sents or len(sents) != len(annots):
            continue
        # Keep passage-grouped family ID so all sentences from one biography stay in same split!
        fam = f"wikibio_passage_{idx}"
        # Pick at most 1 accurate and 1 inaccurate per passage for balance
        got_pos, got_neg = False, False
        for s_idx, (s, a) in enumerate(zip(sents, annots)):
            if word_count(s) < 8:
                continue
            if a == "accurate" and not got_pos and len(wb_pos) < 100:
                wb_pos.append({"id": f"wb_pos_{idx}_{s_idx}", "source_family": fam, "source": wiki_text[:1800], "candidate": s.strip(), "label": 1})
                got_pos = True
            elif a in ("major_inaccurate", "minor_inaccurate") and not got_neg and len(wb_neg) < 100:
                wb_neg.append({"id": f"wb_neg_{idx}_{s_idx}", "source_family": fam, "source": wiki_text[:1800], "candidate": s.strip(), "label": 0})
                got_neg = True
        if len(wb_pos) >= 100 and len(wb_neg) >= 100:
            break
    print(f"[W1.1] WikiBio-GPT3 collected: pos={len(wb_pos)}, neg={len(wb_neg)}")

    # Build 8 controlled classes (200 each; for entity_role_reversal use 100 synthetic + 100 PAWS natural negatives)
    for cls_name, mut_fn in class_specs:
        target_n = 100 if cls_name == "entity_role_reversal" else 200
        per_g = target_n // 4
        cls_count = 0
        for g in sorted(h1_pools.keys()):
            g_count = 0
            for item in h1_pools[g]:
                if g_count >= per_g:
                    break
                if (cls_name, item["source_id"]) in used_h1_sources:
                    continue
                cand = mut_fn(item["text"])
                if cand is not None:
                    used_h1_sources.add((cls_name, item["source_id"]))
                    h1_rows.append({
                        "id": f"h1_{cls_name}_{cls_count:04d}",
                        "source_family": item["source_id"],
                        "genre": g,
                        "corruption_class": cls_name,
                        "stratum": "controlled_minimal_edit",
                        "label": 0,  # 0 = corrupted
                        "is_exact_copy": False,
                        "split": _assign_h1_split(item["source_id"]),
                        "source": item["text"],
                        "candidate": cand,
                        "token_change_fraction": round(token_change_fraction(item["text"], cand), 4),
                    })
                    g_count += 1
                    cls_count += 1
        # Fill any shortfall from across all genres
        if cls_count < target_n:
            all_h1 = [x for pool in h1_pools.values() for x in pool]
            for item in all_h1:
                if cls_count >= target_n:
                    break
                if (cls_name, item["source_id"]) in used_h1_sources:
                    continue
                cand = mut_fn(item["text"])
                if cand is not None:
                    used_h1_sources.add((cls_name, item["source_id"]))
                    h1_rows.append({
                        "id": f"h1_{cls_name}_{cls_count:04d}",
                        "source_family": item["source_id"],
                        "genre": item["genre"],
                        "corruption_class": cls_name,
                        "stratum": "controlled_minimal_edit",
                        "label": 0,
                        "is_exact_copy": False,
                        "split": _assign_h1_split(item["source_id"]),
                        "source": item["text"],
                        "candidate": cand,
                        "token_change_fraction": round(token_change_fraction(item["text"], cand), 4),
                    })
                    cls_count += 1
        print(f"[W1.1] H1 class {cls_name}: {cls_count} controlled pairs")

    # Add 100 PAWS natural role-reversal pairs to entity_role_reversal
    for i, entry in enumerate(paws_neg[:100]):
        h1_rows.append({
            "id": f"h1_entity_role_reversal_paws_{i:04d}",
            "source_family": entry["source_family"],
            "genre": "wikipedia_encyclopedic",
            "corruption_class": "entity_role_reversal",
            "stratum": "natural_paws_role_reversal",
            "label": 0,
            "is_exact_copy": False,
            "split": _assign_h1_split(entry["source_family"]),
            "source": entry["source"],
            "candidate": entry["candidate"],
            "token_change_fraction": round(token_change_fraction(entry["source"], entry["candidate"]), 4),
        })

    # Natural stratum: 100 PAWS neg + 100 PAWS pos + 100 WikiBio neg + 100 WikiBio pos = 400
    for i, entry in enumerate(paws_neg[100:200]):
        h1_rows.append({
            "id": f"h1_natural_paws_neg_{i:04d}",
            "source_family": entry["source_family"],
            "genre": "wikipedia_encyclopedic",
            "corruption_class": "natural_paws_nonparaphrase",
            "stratum": "natural_paws",
            "label": 0,
            "is_exact_copy": False,
            "split": _assign_h1_split(entry["source_family"]),
            "source": entry["source"],
            "candidate": entry["candidate"],
            "token_change_fraction": round(token_change_fraction(entry["source"], entry["candidate"]), 4),
        })
    for i, entry in enumerate(paws_pos[:300]):
        h1_rows.append({
            "id": f"h1_natural_paws_pos_{i:04d}",
            "source_family": entry["source_family"],
            "genre": "wikipedia_encyclopedic",
            "corruption_class": "faithful_positive_paws",
            "stratum": "natural_paws",
            "label": 1,
            "is_exact_copy": False,
            "split": _assign_h1_split(entry["source_family"]),
            "source": entry["source"],
            "candidate": entry["candidate"],
            "token_change_fraction": round(token_change_fraction(entry["source"], entry["candidate"]), 4),
        })
    for i, entry in enumerate(wb_neg[:100]):
        h1_rows.append({
            "id": f"h1_natural_wikibio_neg_{i:04d}",
            "source_family": entry["source_family"],
            "genre": "wikipedia_encyclopedic",
            "corruption_class": "natural_wikibio_hallucination",
            "stratum": "natural_wikibio",
            "label": 0,
            "is_exact_copy": False,
            "split": _assign_h1_split(entry["source_family"]),
            "source": entry["source"],
            "candidate": entry["candidate"],
            "token_change_fraction": 1.0,
        })
    for i, entry in enumerate(wb_pos[:100]):
        h1_rows.append({
            "id": f"h1_natural_wikibio_pos_{i:04d}",
            "source_family": entry["source_family"],
            "genre": "wikipedia_encyclopedic",
            "corruption_class": "faithful_positive_wikibio",
            "stratum": "natural_wikibio",
            "label": 1,
            "is_exact_copy": False,
            "split": _assign_h1_split(entry["source_family"]),
            "source": entry["source"],
            "candidate": entry["candidate"],
            "token_change_fraction": 1.0,
        })

    # Add 400 non-identical multi-genre meaning-preserving positive controls (100/genre) + 100 exact-copy sanity checks
    pos_para_count = 0
    for g in sorted(h1_pools.keys()):
        g_pos = 0
        for item in h1_pools[g]:
            if g_pos >= 100:
                break
            cand = make_meaning_preserving_paraphrase(item["text"], rng)
            if cand is not None:
                h1_rows.append({
                    "id": f"h1_pos_paraphrase_{pos_para_count:04d}",
                    "source_family": item["source_id"],
                    "genre": g,
                    "corruption_class": "faithful_positive_paraphrase",
                    "stratum": "controlled_positive",
                    "label": 1,
                    "is_exact_copy": False,
                    "split": _assign_h1_split(item["source_id"]),
                    "source": item["text"],
                    "candidate": cand,
                    "token_change_fraction": round(token_change_fraction(item["text"], cand), 4),
                })
                g_pos += 1
                pos_para_count += 1
    exact_count = 0
    for g in sorted(h1_pools.keys()):
        for item in h1_pools[g][-25:]:
            h1_rows.append({
                "id": f"h1_pos_exact_copy_{exact_count:04d}",
                "source_family": item["source_id"],
                "genre": g,
                "corruption_class": "exact_copy_sanity",
                "stratum": "exact_copy_sanity",
                "label": 1,
                "is_exact_copy": True,
                "split": _assign_h1_split(item["source_id"]),
                "source": item["text"],
                "candidate": item["text"],
                "token_change_fraction": 0.0,
            })
            exact_count += 1

    # Assert strict H1 ∩ H2 = ∅ and >= 250 non-identical Dev positives
    h1_fams = {r["source_family"] for r in h1_rows}
    h2_fams = {f["source_id"] for f in h2_families} | {f["neutral_distractor_id"] for f in h2_families}
    assert h1_fams.isdisjoint(h2_fams), "LEAKAGE: H1 and H2 share source_family!"
    dev_noncopy_pos = sum(1 for r in h1_rows if r["split"] == "dev" and r["label"] == 1 and not r["is_exact_copy"])
    print(f"[W1.1] MUTATION-BENCH-v2 total={len(h1_rows)}, dev_noncopy_positives={dev_noncopy_pos} (target >= 250)")
    assert dev_noncopy_pos >= 250, f"Insufficient non-identical Dev positives: {dev_noncopy_pos}"

    # 4. Build H3 RAID Multi-Domain Panel: 800 source_id families x 3 variants (human, ai_raw, ai_paraphrase) = 2,400 docs
    # RAID train.csv (~11.8 GB) is sorted alphabetically by `domain`; binary-search each domain's byte offset
    # on the exact pinned HF revision via HTTP Range requests so we never download irrelevant domains/attacks.
    print("[W1.1] Streaming RAID (800 source_id families across 6 domains via pinned Range index)...")
    csv.field_size_limit(10 * 1024 * 1024)
    raid_spec = DATASETS["raid"]
    raid_url = f"https://huggingface.co/datasets/{raid_spec['repo_id']}/resolve/{raid_spec['revision']}/train.csv"
    target_domains = ["abstracts", "news", "wiki", "reviews", "books", "recipes"]
    per_domain_fams = {"abstracts": 134, "news": 134, "wiki": 133, "reviews": 133, "books": 133, "recipes": 133}  # sum = 800
    valid_raid_domains = {"abstracts", "books", "czech", "german", "news", "poetry", "recipes", "reddit", "reviews", "wiki"}
    uuid_row_re = re.compile(rb"\n([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12},[0-9a-f]{8}-[0-9a-f]{4}-)")

    # Discover exact file size and CSV header
    req0 = urllib.request.Request(raid_url, headers={"Range": "bytes=0-4095"})
    with urllib.request.urlopen(req0, timeout=30) as resp0:
        cr = resp0.headers.get("Content-Range", "")
        raid_total_bytes = int(cr.split("/")[-1])
        first_chunk = resp0.read().decode("utf-8", errors="ignore")
    raid_header = next(csv.reader([first_chunk.splitlines()[0]]))
    col_idx = {name: i for i, name in enumerate(raid_header)}

    def _probe_domain_at(byte_offset: int) -> str | None:
        end = min(raid_total_bytes - 1, byte_offset + 65535)
        req = urllib.request.Request(raid_url, headers={"Range": f"bytes={byte_offset}-{end}"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw_b = resp.read()
        if byte_offset > 0:
            m = uuid_row_re.search(raw_b)
            if not m:
                return None
            raw_b = raw_b[m.start(1):]
        else:
            nl = raw_b.find(b"\n")
            if nl < 0:
                return None
            raw_b = raw_b[nl + 1:]
        text_s = raw_b.decode("utf-8", errors="ignore")
        for row in csv.reader(io.StringIO(text_s)):
            if len(row) > col_idx["domain"] and row[col_idx["domain"]] in valid_raid_domains:
                return row[col_idx["domain"]]
        return None

    def _find_domain_start(dom: str) -> int:
        if dom == "abstracts":
            return 0
        lo, hi = 0, raid_total_bytes - 1
        for _ in range(22):
            if hi - lo <= 2 * 1024 * 1024:
                break
            mid = (lo + hi) // 2
            mid_dom = _probe_domain_at(mid)
            if mid_dom is None:
                lo = mid
                continue
            if mid_dom < dom:
                lo = mid
            else:
                hi = mid
        return max(0, lo - 2 * 1024 * 1024)

    class _PrefixedReader(io.RawIOBase):
        def __init__(self, prefix: bytes, stream):
            self._buf = memoryview(prefix)
            self._pos = 0
            self._stream = stream

        def readable(self):
            return True

        def read(self, size=-1):
            if self._pos < len(self._buf):
                if size is None or size < 0:
                    head = bytes(self._buf[self._pos:])
                    self._pos = len(self._buf)
                    return head + self._stream.read()
                end = min(len(self._buf), self._pos + size)
                out = bytes(self._buf[self._pos:end])
                self._pos = end
                return out
            return self._stream.read(size)

        def readinto(self, b):
            data = self.read(len(b))
            n = len(data)
            b[:n] = data
            return n

    def _collect_raid_domain(dom: str) -> list[dict]:
        need = per_domain_fams[dom]
        start_off = _find_domain_start(dom)
        print(f"[W1.1] RAID domain {dom}: binary-search start offset {start_off // (1024 * 1024)} MiB (need {need} families)")
        buckets: dict[str, dict] = {}
        completed: list[dict] = []
        idx_sid = col_idx["source_id"]
        idx_model = col_idx["model"]
        idx_attack = col_idx["attack"]
        idx_dom = col_idx["domain"]
        idx_gen = col_idx["generation"]

        req = urllib.request.Request(raid_url, headers={"Range": f"bytes={start_off}-{raid_total_bytes - 1}"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            if start_off == 0:
                init_buf = b""
                while b"\n" not in init_buf:
                    chunk = resp.read(8192)
                    if not chunk:
                        break
                    init_buf += chunk
                nl = init_buf.find(b"\n")
                aligned = init_buf[nl + 1:]
            else:
                init_buf = b""
                aligned = b""
                for _ in range(32):
                    chunk = resp.read(32768)
                    if not chunk:
                        break
                    init_buf += chunk
                    m = uuid_row_re.search(init_buf)
                    if m:
                        aligned = init_buf[m.start(1):]
                        break
            text_stream = io.TextIOWrapper(io.BufferedReader(_PrefixedReader(aligned, resp), buffer_size=262144), encoding="utf-8", errors="replace", newline="")
            reader = csv.reader(text_stream)
            seen_target = False
            for row in reader:
                if len(row) <= idx_gen:
                    continue
                r_dom = row[idx_dom]
                if r_dom != dom:
                    if seen_target and r_dom in valid_raid_domains and r_dom > dom:
                        break
                    continue
                seen_target = True
                model = row[idx_model]
                attack = row[idx_attack]
                if model == "human" and attack == "none":
                    variant = "human"
                elif model != "human" and attack == "none":
                    variant = "ai_raw"
                elif model != "human" and attack == "paraphrase":
                    variant = "ai_paraphrase"
                else:
                    continue

                sid = row[idx_sid]
                if not sid:
                    continue
                bucket = buckets.get(sid)
                if bucket is not None and (variant in bucket or len(bucket) == 3):
                    continue
                gen_text = row[idx_gen].strip()
                if not gen_text:
                    continue
                sents = split_sentences(gen_text)
                wc = word_count(gen_text)
                if len(sents) < 4 or wc < 80 or wc > 450:
                    continue
                if bucket is None:
                    bucket = {}
                    buckets[sid] = bucket
                bucket[variant] = {
                    "doc_id": f"raid_{dom}_{sid}_{variant}",
                    "source_id": f"raid_{dom}_{sid}",
                    "domain": dom,
                    "variant": variant,
                    "label_ai": 0 if variant == "human" else 1,
                    "generator_model": model,
                    "attack": attack,
                    "text": gen_text,
                    "text_sha256": sha256_str(gen_text),
                    "n_sentences": len(sents),
                    "n_words": wc,
                }
                if len(bucket) == 3:
                    completed.append(bucket)
                    if len(completed) >= need:
                        break
        return completed

    completed_fams: dict[str, list[dict]] = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {dom: pool.submit(_collect_raid_domain, dom) for dom in target_domains}
        for dom in target_domains:
            completed_fams[dom] = futs[dom].result()
            assert len(completed_fams[dom]) == per_domain_fams[dom], f"RAID domain {dom}: got {len(completed_fams[dom])}, expected {per_domain_fams[dom]}"

    raid_docs = []
    gtcl_rng = random.Random(SEED + 1)
    ood_test_domains = {"books", "recipes"}
    for dom in target_domains:
        print(f"[W1.1] RAID domain {dom}: {len(completed_fams[dom])} complete 3-variant families")
        for fam_idx, bucket in enumerate(completed_fams[dom]):
            for var in ("human", "ai_raw", "ai_paraphrase"):
                d = bucket[var]
                d["gtcl_random_split"] = "test" if gtcl_rng.random() < 0.20 else "train"
                d["ood_domain_split"] = "ood_test" if dom in ood_test_domains else ("id_dev" if fam_idx % 5 == 0 else "id_train")
                raid_docs.append(d)

    # Create 600 sentence-permuted controls (100/domain from complete families)
    raid_permuted = []
    for dom in target_domains:
        dom_docs = [d for d in raid_docs if d["domain"] == dom]
        rng.shuffle(dom_docs)
        for d in dom_docs[:100]:
            sents = split_sentences(d["text"])
            perm = list(sents)
            # Guaranteed derangement (not identical order)
            for _ in range(10):
                rng.shuffle(perm)
                if perm != sents:
                    break
            if perm == sents:
                perm = sents[1:] + sents[:1]
            perm_text = " ".join(perm)
            raid_permuted.append({
                **d,
                "doc_id": d["doc_id"] + "__permuted",
                "is_permuted_control": True,
                "text": perm_text,
                "text_sha256": sha256_str(perm_text),
            })

    # Write working artifacts
    def write_jsonl(path: Path, rows: list[dict]) -> str:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return hashlib.sha256(path.read_bytes()).hexdigest()

    h1_sha = write_jsonl(OUT_DIR / "mutation_bench_v2.jsonl", h1_rows)
    h2_sha = write_jsonl(OUT_DIR / "h2_families_120.jsonl", h2_families)
    raid_sha = write_jsonl(OUT_DIR / "h3_raid_docs.jsonl", raid_docs)
    raid_perm_sha = write_jsonl(OUT_DIR / "h3_raid_permuted_600.jsonl", raid_permuted)

    # Compact public-safe summary manifest (NO raw copyrighted text!)
    summary = {
        "burst": "W1.1",
        "seed": SEED,
        "elapsed_seconds": round(time.time() - t0, 2),
        "h1_mutation_bench_v2": {
            "total_pairs": len(h1_rows),
            "dev_pairs": sum(1 for r in h1_rows if r["split"] == "dev"),
            "test_pairs": sum(1 for r in h1_rows if r["split"] == "test"),
            "dev_noncopy_positives": dev_noncopy_pos,
            "exact_copy_sanity_count": sum(1 for r in h1_rows if r["is_exact_copy"]),
            "h1_h2_disjoint": True,
            "by_class": {c: sum(1 for r in h1_rows if r["corruption_class"] == c) for c in sorted({r["corruption_class"] for r in h1_rows})},
            "jsonl_sha256": h1_sha,
        },
        "h2_120_families": {
            "total_families": len(h2_families),
            "dev_families": 40,
            "test_families": 80,
            "gold_audit_30": 30,
            "h4_slice_40": 40,
            "a5_same_genre_verified": all(f["neutral_distractor_genre"] == f["genre"] for f in h2_families),
            "a5_mean_abs_word_diff": round(sum(abs(f["source_words"] - f["neutral_distractor_words"]) for f in h2_families) / len(h2_families), 2),
            "jsonl_sha256": h2_sha,
        },
        "h3_raid_panel": {
            "total_intact_docs": len(raid_docs),
            "total_source_id_families": len({d["source_id"] for d in raid_docs}),
            "per_domain_families": {dom: len(completed_fams[dom]) for dom in target_domains},
            "permuted_controls": len(raid_permuted),
            "ood_test_domains": sorted(list(ood_test_domains)),
            "raid_jsonl_sha256": raid_sha,
            "raid_perm_jsonl_sha256": raid_perm_sha,
        },
    }
    (OUT_DIR / "w1_corpora_manifest.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"EMIT_JSON: {json.dumps(summary)}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
