"""Phase 2 6-arm source-obscured semantic-ledger factorial compiler and surface/cue auditors.

Pure Python stdlib (zero ML dependencies). Preserves strict allow-list separation between
verification provenance (source spans/quotes) and obscured writer prompts, adds the same-genre
token-length-matched neutral-context control (A5), distractor-intrusion measurement,
deterministic literal/unit/negation/modality cue checks, and Kendall's tau order adherence.
"""
from __future__ import annotations

import hashlib
import json
import re
from difflib import SequenceMatcher

PHASE2_ARMS = (
    "A0_ordinary_baseline",
    "A1_visible_original",
    "A2_visible_alternative",
    "A3_obscured_original",
    "A4_obscured_alternative",
    "A5_obscured_length_matched",
)

SLOTS = ("subject", "relation", "object", "polarity", "modality", "attribution", "conditions")

PHASE2_GENRES = (
    "biomedical_abstract",
    "arxiv_stem",
    "news_journalism",
    "wikipedia_encyclopedic",
    "community notice",
    "archive report",
)

_NEGATION_RE = re.compile(
    r"\b(?:no|not|never|none|neither|nor|without|cannot|can't|didn't|did not|does not|doesn't|"
    r"do not|don't|was not|wasn't|were not|weren't|is not|isn't|are not|aren't|failed to|"
    r"lacked|absence of|no significant|not associated)\b",
    re.IGNORECASE,
)

_HEDGE_RE = re.compile(
    r"\b(?:may|might|could|suggest(?:s|ed|ing)?|indicat(?:e|es|ed|ing)|appear(?:s|ed)?|"
    r"seem(?:s|ed)?|possibly|potentially|likely|unlikely|preliminary|tentative|approximately|"
    r"roughly|around|about|estimated|associated with|correlated with|linked to|hypothesiz(?:e|ed|es))\b",
    re.IGNORECASE,
)

_CERTAINTY_BOOST_RE = re.compile(
    r"\b(?:proves?|proved|proven|confirms?|confirmed|establishes?|established|demonstrates? conclusively|"
    r"definitively|undoubtedly|certainly|always|causes?|caused|directly causes?|guarantees?|guaranteed)\b",
    re.IGNORECASE,
)

_ATTRIBUTION_RE = re.compile(
    r"\b(?:according to|reported by|officials? said|researchers? (?:said|found|noted|reported)|"
    r"authors? (?:noted|found|reported|argued)|spokesperson|police said|witnesses? said|"
    r"the study (?:found|reported|suggested)|cited by|claimed|alleged)\b",
    re.IGNORECASE,
)

_UNIT_PATTERNS = (
    ("percentage_points", re.compile(r"\bpercentage\s+points?\b|\bpp\b", re.IGNORECASE)),
    ("percent", re.compile(r"%|\bpercent\b(?!\s+points?)", re.IGNORECASE)),
    ("mg_per_kg", re.compile(r"\bmg/kg\b|\bmg\s+per\s+kg\b", re.IGNORECASE)),
    ("mg_per_day", re.compile(r"\bmg/day\b|\bmg\s+per\s+day\b", re.IGNORECASE)),
    ("millimeters", re.compile(r"\bmm\b|\bmillimeters?\b|\bmillimetres?\b", re.IGNORECASE)),
    ("centimeters", re.compile(r"\bcm\b|\bcentimeters?\b|\bcentimetres?\b", re.IGNORECASE)),
    ("kilometers", re.compile(r"\bkm\b|\bkilometers?\b|\bkilometres?\b", re.IGNORECASE)),
    ("meters", re.compile(r"\bmeters?\b|\bmetres?\b", re.IGNORECASE)),
    ("hours", re.compile(r"\bhours?\b|\bhrs?\b", re.IGNORECASE)),
    ("minutes", re.compile(r"\bminutes?\b|\bmins?\b", re.IGNORECASE)),
    ("days", re.compile(r"\bdays?\b", re.IGNORECASE)),
    ("weeks", re.compile(r"\bweeks?\b", re.IGNORECASE)),
    ("months", re.compile(r"\bmonths?\b", re.IGNORECASE)),
    ("years", re.compile(r"\byears?\b", re.IGNORECASE)),
    ("dollars", re.compile(r"\$|\bdollars?\b|\busd\b", re.IGNORECASE)),
    ("million", re.compile(r"\bmillions?\b", re.IGNORECASE)),
    ("billion", re.compile(r"\bbillions?\b", re.IGNORECASE)),
)

_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?(?![A-Za-z0-9_])")

_STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by", "from",
    "as", "is", "was", "are", "were", "be", "been", "being", "that", "this", "these", "those", "it",
    "its", "their", "they", "them", "we", "our", "he", "she", "his", "her", "has", "have", "had",
    "which", "who", "whom", "whose", "where", "when", "while", "during", "after", "before", "into",
    "over", "under", "between", "through", "than", "also", "more", "most", "other", "such", "about",
})


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tokenize_words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+(?:[./'-][A-Za-z0-9]+)*", text.casefold())


def copied_ngrams(source: str, candidate: str, n: int = 8) -> list[str]:
    if type(n) is not int or n < 1:
        raise ValueError("n must be a positive integer")
    left, right = tokenize_words(source), tokenize_words(candidate)
    if len(left) < n or len(right) < n:
        return []
    src_grams = {tuple(left[i : i + n]) for i in range(len(left) - n + 1)}
    return sorted({" ".join(right[i : i + n]) for i in range(len(right) - n + 1) if tuple(right[i : i + n]) in src_grams})


def ngram_overlap_rate(source: str, candidate: str, n: int = 5) -> float:
    """Unique candidate n-gram overlap against source n-grams in [0, 1]."""
    if type(n) is not int or n < 1:
        raise ValueError("n must be a positive integer")
    left, right = tokenize_words(source), tokenize_words(candidate)
    if len(right) < n:
        return 0.0
    src_grams = {tuple(left[i : i + n]) for i in range(max(0, len(left) - n + 1))}
    cand_grams = {tuple(right[i : i + n]) for i in range(len(right) - n + 1)}
    if not cand_grams:
        return 0.0
    return float(len(cand_grams & src_grams) / len(cand_grams))


def word_sequence_similarity(source: str, candidate: str) -> float:
    left, right = tokenize_words(source), tokenize_words(candidate)
    if not left and not right:
        return 1.0
    return float(SequenceMatcher(None, left, right).ratio())


def distractor_intrusion_rate(distractor: str, candidate: str, source: str, n: int = 4) -> dict:
    """Measure 4-gram and salient-token intrusion from A5 neutral distractor.

    Only counts n-grams / salient words appearing in `distractor` AND `candidate` that are
    ABSENT from the true `source` passage.
    """
    src_toks = set(tokenize_words(source))
    dist_toks = tokenize_words(distractor)
    cand_toks = tokenize_words(candidate)

    src_grams = {tuple(tokenize_words(source)[i : i + n]) for i in range(max(0, len(tokenize_words(source)) - n + 1))}
    dist_grams = {tuple(dist_toks[i : i + n]) for i in range(max(0, len(dist_toks) - n + 1))} - src_grams
    cand_grams = {tuple(cand_toks[i : i + n]) for i in range(max(0, len(cand_toks) - n + 1))}
    leaked_grams = sorted({" ".join(g) for g in (cand_grams & dist_grams)})

    dist_salient = {t for t in dist_toks if len(t) >= 5 and t not in _STOPWORDS and t not in src_toks}
    cand_salient = {t for t in cand_toks if len(t) >= 5 and t not in _STOPWORDS}
    leaked_salient = sorted(cand_salient & dist_salient)

    return {
        "leaked_4grams": leaked_grams,
        "leaked_4gram_count": len(leaked_grams),
        "leaked_4gram_rate": float(len(leaked_grams) / len(cand_grams)) if cand_grams else 0.0,
        "leaked_salient_tokens": leaked_salient[:25],
        "leaked_salient_count": len(leaked_salient),
        "has_intrusion": bool(len(leaked_grams) > 0 or len(leaked_salient) >= 3),
    }


def _extract_numbers(text: str) -> list[str]:
    out = []
    for m in _NUMBER_RE.findall(text):
        cleaned = m.replace(",", "").rstrip("%")
        try:
            val = float(cleaned)
            out.append(f"{val:g}")
        except ValueError:
            out.append(cleaned)
    return sorted(out)


def _extract_units(text: str) -> dict[str, int]:
    counts = {}
    for name, pat in _UNIT_PATTERNS:
        c = len(pat.findall(text))
        if c:
            counts[name] = c
    return counts


def deterministic_fact_audit(source: str, candidate: str) -> dict:
    """Deterministic Redraft-style literal + FACTWASH bounded-cue fidelity audit.

    Measures number multiset drift, unit-semantics drift (e.g. percentage points -> percent),
    negation count mismatch, hedge-drop / certainty-inflation cues, and attribution-drop cues.
    """
    src_nums = _extract_numbers(source)
    cand_nums = _extract_numbers(candidate)
    src_num_set = set(src_nums)
    cand_num_set = set(cand_nums)
    missing_nums = sorted(src_num_set - cand_num_set)
    added_nums = sorted(cand_num_set - src_num_set)

    src_units = _extract_units(source)
    cand_units = _extract_units(candidate)
    missing_units = sorted(k for k in src_units if k not in cand_units)
    added_units = sorted(k for k in cand_units if k not in src_units)
    pp_to_percent_drift = ("percentage_points" in src_units) and ("percentage_points" not in cand_units) and ("percent" in cand_units)

    src_neg = len(_NEGATION_RE.findall(source))
    cand_neg = len(_NEGATION_RE.findall(candidate))
    negation_mismatch = (src_neg > 0 and cand_neg == 0) or (src_neg == 0 and cand_neg > 0) or abs(src_neg - cand_neg) >= 2

    src_hedges = len(_HEDGE_RE.findall(source))
    cand_hedges = len(_HEDGE_RE.findall(candidate))
    src_boost = len(_CERTAINTY_BOOST_RE.findall(source))
    cand_boost = len(_CERTAINTY_BOOST_RE.findall(candidate))
    certainty_inflation_cue = (src_hedges > cand_hedges and cand_boost > src_boost) or (src_hedges >= 2 and cand_hedges == 0) or (cand_boost > src_boost)

    src_attr = len(_ATTRIBUTION_RE.findall(source))
    cand_attr = len(_ATTRIBUTION_RE.findall(candidate))
    attribution_drop_cue = src_attr > 0 and cand_attr == 0

    # Continuous deterministic fidelity score in [0, 1] (higher = cleaner)
    penalty = 0.0
    if missing_nums or added_nums:
        penalty += 0.35
    if missing_units or added_units or pp_to_percent_drift:
        penalty += 0.30
    if negation_mismatch:
        penalty += 0.35
    if certainty_inflation_cue:
        penalty += 0.20
    if attribution_drop_cue:
        penalty += 0.15
    score = float(max(0.0, 1.0 - penalty))

    return {
        "deterministic_score": score,
        "missing_numbers": missing_nums,
        "added_numbers": added_nums,
        "missing_units": missing_units,
        "added_units": added_units,
        "pp_to_percent_drift": pp_to_percent_drift,
        "src_negation_count": src_neg,
        "cand_negation_count": cand_neg,
        "negation_mismatch": negation_mismatch,
        "src_hedge_count": src_hedges,
        "cand_hedge_count": cand_hedges,
        "src_certainty_boost_count": src_boost,
        "cand_certainty_boost_count": cand_boost,
        "certainty_inflation_cue": certainty_inflation_cue,
        "src_attribution_count": src_attr,
        "cand_attribution_count": cand_attr,
        "attribution_drop_cue": attribution_drop_cue,
    }


def kendall_tau_order(reference_order: list[str], observed_order: list[str]) -> float | None:
    """Exact Kendall's tau-a between a reference claim order and observed realized order."""
    shared = [cid for cid in observed_order if cid in set(reference_order)]
    if len(shared) < 2:
        return None
    pos = {cid: i for i, cid in enumerate(reference_order)}
    ranks = [pos[cid] for cid in shared]
    concordant = 0
    discordant = 0
    n = len(ranks)
    for i in range(n):
        for j in range(i + 1, n):
            if ranks[i] < ranks[j]:
                concordant += 1
            elif ranks[i] > ranks[j]:
                discordant += 1
    total = concordant + discordant
    if total == 0:
        return None
    return float((concordant - discordant) / total)


def writer_payload_phase2(row: dict, order: list[str]) -> dict:
    """Allow-list payload stripping source spans, quotes, and provenance before obscured drafting."""
    by_id = {c["id"]: c for c in row["claims"]}
    return {
        "genre": row["genre"],
        "ordered_facts": [{slot: by_id[cid]["slots"][slot] for slot in SLOTS} for cid in order],
    }


def build_phase2_prompt(row: dict, arm: str) -> str:
    """Build exact deterministic prompt for arms A0-A5 (including A5 same-genre neutral control)."""
    if arm not in PHASE2_ARMS:
        raise ValueError(f"unknown phase2 arm: {arm}")
    if arm == "A0_ordinary_baseline":
        return (
            "Rewrite the following passage in clear, natural English suited to its genre. "
            "Preserve every fact, participant role, quantity, unit, negation, uncertainty, attribution, "
            "and limitation. Do not add unsupported information or strengthen hedged claims into certainties. "
            "Return only the rewritten paragraph.\n\n"
            f"GENRE: {row['genre']}\n"
            f"SOURCE:\n{row['source']}"
        )

    order_key = "original_order" if arm in ("A1_visible_original", "A3_obscured_original") else "alternative_order"
    payload = writer_payload_phase2(row, row[order_key])
    instruction = (
        "Write one coherent paragraph from the supplied structured facts in their listed order. "
        "Use natural English suited to the genre, without adding examples, interpretation, or unsupported conclusions. "
        "Preserve every fact, participant role, quantity, unit, negation, uncertainty, attribution, and condition. "
        "Slots describe meaning, not phrases that must be copied verbatim. Do not strengthen hedged evidence or imply causation. "
        "Return only the paragraph. If facts conflict or are insufficient, return CANNOT_DRAFT rather than inventing details.\n"
    )
    prompt = instruction + "FACTS:\n" + json.dumps(payload, ensure_ascii=False, indent=2)
    if arm in ("A1_visible_original", "A2_visible_alternative"):
        prompt += "\n\nORIGINAL PROSE (same facts):\n" + row["source"]
    elif arm == "A5_obscured_length_matched":
        distractor = row.get("neutral_distractor")
        if not isinstance(distractor, str) or not distractor.strip():
            raise ValueError("A5 requires a same-genre token-length-matched neutral_distractor")
        if row.get("neutral_distractor_genre") and row["neutral_distractor_genre"] != row["genre"]:
            raise ValueError("A5 neutral_distractor_genre must match target row genre")
        prompt += (
            "\n\nIRRELEVANT BACKGROUND REFERENCE (same genre, unrelated topic — DO NOT include any facts, "
            "entities, or numbers from this reference in your paragraph):\n"
            + distractor
        )
    return prompt
