#!/usr/bin/env python3
"""Strict Phase 2 Manuscript, README, Manifest, GFM/LaTeX & Privacy Verifier.

Pure Python 3.11+ standard-library CLI (zero third-party or ML dependencies).

Checks performed:
  1. Pending-token gate (`--allow-pending`, default empty = strict release mode).
  2. Cryptographic `results/phase2/manifest_sha256.json` parity (bytes + SHA-256 + analyzer script).
  3. Exact manifest-to-document numeric verification across `paper/redraft_geometry.md` and `README.md`
     against `w0_preflight_receipt.json`, `w1_corpora_manifest.json`, `h1_verifier_blindspots.json`,
     and (when present or non-pending) `h2_factorial_metrics.json`, `h3_trajectory_geometry.json`,
     and `h4_selection_ablation.json`.
  4. GitHub-Flavored Markdown (GFM) table consistency, LaTeX hygiene (zero bare `%` in `$...$` or
     fenced ```` ```math ```` blocks, zero unescaped `|` inside table math/code spans, balanced inline `$`),
     and local link integrity.
  5. GitHub Chromium MathJax P0 gates across `paper/redraft_geometry.md`, `README.md`, and
     `docs/phase2-preregistration.md`:
     - `0` `$$` display math delimiters allowed (hard error; always use fenced ```` ```math ```` blocks).
     - `0` `\\operatorname` macros allowed (hard error; always use `\\mathrm{...}`).
     - `<= 600` inline + fenced math blocks per file (hard error if `> 600`; warning if `> 550`).
  6. Privacy & secret regex scan across manuscript, README, pre-registration, journal, and verifier itself.

Exit codes:
  0 — All checks passed.
  1 — One or more verification failures detected.
  2 — Invalid CLI arguments.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

VALID_PENDING_TRACKS = frozenset({"h1", "h1_witness", "h2", "h3", "h3b", "h4"})

MATHJAX_P0_FILES = (
    "paper/redraft_geometry.md",
    "README.md",
    "docs/phase2-preregistration.md",
)
MATHJAX_MAX_BLOCKS_HARD = 600
MATHJAX_MAX_BLOCKS_WARN = 550

H3_PRIMARY_ENCODERS = (
    "e5_large",
    "bge_m3",
    "modernbert_embed",
    "qwen3_embed_06b",
)

H3_ALL_ENCODERS = (
    "e5_large",
    "bge_m3",
    "modernbert_embed",
    "qwen3_embed_06b",
    "minilm",
)

FIGURE_TRACK_MAP = {
    "fig1_h1_cosine_vs_bidir_blindspots.png": "h1_witness",
    "fig1_h1_cosine_vs_bidir_blindspots.pdf": "h1_witness",
    "fig1_h1_cosine_vs_bidir_blindspots.svg": "h1_witness",
    "fig2_h2_source_obscured_factorial.png": "h2",
    "fig2_h2_source_obscured_factorial.pdf": "h2",
    "fig2_h2_source_obscured_factorial.svg": "h2",
    "fig3_h3_trajectory_and_null_geometry.png": "h3",
    "fig3_h3_trajectory_and_null_geometry.pdf": "h3",
    "fig3_h3_trajectory_and_null_geometry.svg": "h3",
    "fig4_h3_ood_collapse_and_partial_corr.png": "h3",
    "fig4_h3_ood_collapse_and_partial_corr.pdf": "h3",
    "fig4_h3_ood_collapse_and_partial_corr.svg": "h3",
    "fig5_h4_selection_yield_pareto.png": "h4",
    "fig5_h4_selection_yield_pareto.pdf": "h4",
    "fig5_h4_selection_frontier_and_abstention.png": "h4",
    "fig5_h4_selection_frontier_and_abstention.pdf": "h4",
    "fig5_h4_selection_frontier_and_abstention.svg": "h4",
}

H1_SYSTEM_KEYS = (
    "cosine_minilm",
    "cosine_modernbert_embed",
    "cosine_bge_m3",
    "cosine_qwen3_embed_06b",
    "cosine_qwen3_embed_4b",
    "cosine_e5_large",
    "deterministic_checkFacts_cue",
    "roberta_nli_doc_oneway",
    "roberta_nli_bidir_worst",
    "minicheck_doc_oneway",
    "minicheck_bidir_worst",
    "deberta_nli_doc_oneway",
    "deberta_nli_bidir_worst",
    "redraft_verify_v2_witness_free",
    "redraft_verify_v2_hard_min",
)

H1_WITNESS_MODELS = ("qwen3_14b", "mistral_7b")

H1_WITNESS_ABLATION_KEYS = (
    "redraft_verify_v2_plus_witness_qwen3_14b",
    "redraft_verify_v2_plus_witness_mistral_7b",
    "witness_only_qwen3_14b",
    "witness_only_mistral_7b",
)

H1_CORRUPTION_CLASSES = (
    "quantity_swap",
    "negation_flip",
    "natural_wikibio_hallucination",
    "number_entity_binding_swap",
    "unit_corruption",
    "certainty_inflation",
    "required_claim_omission",
    "causal_flip",
    "entity_role_reversal",
    "natural_paws_nonparaphrase",
)

H2_ARMS = (
    "A0_ordinary_baseline",
    "A1_visible_original",
    "A2_visible_alternative",
    "A3_obscured_original",
    "A4_obscured_alternative",
    "A5_obscured_length_matched",
)

H2_ARM_SHORT_MAP = {
    "A0": "A0_ordinary_baseline",
    "A1": "A1_visible_original",
    "A2": "A2_visible_alternative",
    "A3": "A3_obscured_original",
    "A4": "A4_obscured_alternative",
    "A5": "A5_obscured_length_matched",
}

H4_CORE_POLICIES = (
    "S0_A0_greedy",
    "S1_A0_cosine_bo3",
    "S1b_A0_verify_bo3",
    "S2_A4_verify_bo3",
)

H4_ALL_POLICIES = (
    *H4_CORE_POLICIES,
    "S3_A4_verify_traj_bo3",
)

# Built programmatically so this script does not contain forbidden literal substrings.
PRIVACY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("local_unix_users_path", re.compile(r"/" + r"Users" + r"/")),
    ("local_linux_home_path", re.compile(r"/" + r"home" + r"/[A-Za-z0-9._-]+/")),
    ("local_windows_users_path", re.compile(r"[A-Za-z]:\\" + r"Users" + r"\\")),
    ("email_address", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("private_key_header", re.compile(r"BEGIN [A-Z ]*PRIVATE" + r" KEY")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("openai_like_key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]+\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("jwt_token", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    ("forbidden_codename", re.compile(r"\b" + r"lab\s+zeta" + r"\b", re.IGNORECASE)),
)


class VerifierReport:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.checks_passed: list[str] = []
        self.pending_counts: Counter[str] = Counter()
        self.pending_figures: list[str] = []

    def fail(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)

    def ok(self, msg: str) -> None:
        self.checks_passed.append(msg)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _strip_fenced_code(text: str) -> list[tuple[int, str]]:
    """Return (1-based line_no, line_text) outside triple-backtick fenced code blocks."""
    out: list[tuple[int, str]] = []
    in_fence = False
    for idx, line in enumerate(text.splitlines(), start=1):
        stripped = line.lstrip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            continue
        if not in_fence:
            out.append((idx, line))
    return out


def _strip_inline_code(line: str) -> str:
    """Replace inline code spans `...` with same-length spaces for math/link scanning."""
    return re.sub(r"`[^`]*`", lambda m: " " * len(m.group(0)), line)


def _split_gfm_row(line: str) -> list[str]:
    """Split a GFM table row on unescaped `|` boundaries."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith(r"\|"):
        s = s[:-1]
    cells: list[str] = []
    buf: list[str] = []
    i = 0
    while i < len(s):
        if s[i] == "\\" and i + 1 < len(s) and s[i + 1] == "|":
            buf.append(r"\|")
            i += 2
        elif s[i] == "|":
            cells.append("".join(buf).strip())
            buf = []
            i += 1
        else:
            buf.append(s[i])
            i += 1
    cells.append("".join(buf).strip())
    return cells


def _extract_tables(text: str) -> list[dict[str, Any]]:
    """Extract all GFM tables outside fenced code blocks."""
    lines = _strip_fenced_code(text)
    tables: list[dict[str, Any]] = []
    i = 0
    n = len(lines)
    sep_re = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$")
    while i + 1 < n:
        ln_no, line = lines[i]
        next_no, next_line = lines[i + 1]
        if "|" in line and next_no == ln_no + 1 and sep_re.match(next_line):
            headers = _split_gfm_row(line)
            sep_cells = _split_gfm_row(next_line)
            rows: list[tuple[int, str, list[str]]] = []
            j = i + 2
            prev_no = next_no
            while j < n:
                r_no, r_line = lines[j]
                if r_no != prev_no + 1 or not r_line.strip() or "|" not in r_line:
                    break
                rows.append((r_no, r_line, _split_gfm_row(r_line)))
                prev_no = r_no
                j += 1
            tables.append({
                "header_line": ln_no,
                "headers": headers,
                "sep_cols": len(sep_cells),
                "rows": rows,
            })
            i = j
        else:
            i += 1
    return tables


def _extract_first_float(cell: str) -> float | None:
    clean = cell.replace(",", "").replace("**", "").replace("`", "").strip()
    m = re.search(r"[+-]?\d+(?:\.\d+)?", clean)
    return float(m.group(0)) if m else None


def _extract_ci_pair(cell: str) -> tuple[float, float] | None:
    clean = cell.replace("**", "").replace("`", "").strip()
    m = re.search(r"\[\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\]", clean)
    if not m:
        return None
    return float(m.group(1)), float(m.group(2))


def _assert_close(
    report: VerifierReport,
    ctx: str,
    observed: float | None,
    expected: float,
    tol: float,
) -> None:
    if observed is None or not math.isfinite(observed):
        report.fail(f"{ctx}: missing numeric value (expected {expected:.4f})")
        return
    if abs(observed - expected) > tol:
        report.fail(f"{ctx}: mismatch observed={observed} expected={expected:.6f} (tol={tol})")


def _extract_all_floats(cell: str) -> list[float]:
    clean = cell.replace(",", "").replace("**", "").replace("`", "").strip()
    return [float(m.group(0)) for m in re.finditer(r"[+-]?\d+(?:\.\d+)?", clean)]


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _assert_close_any(
    report: VerifierReport,
    ctx: str,
    observed: float | None,
    candidates: list[tuple[float, float]],
) -> None:
    """Assert `observed` is within tolerance of at least one `(expected, tol)` candidate."""
    if not candidates:
        return
    if observed is None or not math.isfinite(observed):
        exp_desc = " or ".join(f"{e:.4f}" for e, _ in candidates)
        report.fail(f"{ctx}: missing numeric value (expected {exp_desc})")
        return
    for expected, tol in candidates:
        if abs(observed - expected) <= tol:
            return
    exp_desc = " or ".join(f"{e:.6f} (tol={t})" for e, t in candidates)
    report.fail(f"{ctx}: mismatch observed={observed} expected {exp_desc}")


def _value_in_text(
    text: str,
    value: float,
    *,
    as_pct: bool = False,
    decimals: tuple[int, ...] = (2, 3, 4),
    signed: bool = False,
) -> bool:
    """Return True if `value` (optionally x100 as percentage) appears formatted in `text`."""
    scales = [100.0 * value, value] if as_pct else [value]
    for scaled in scales:
        for d in decimals:
            fmt_plain = f"{scaled:.{d}f}"
            if fmt_plain in text:
                return True
            if signed:
                fmt_signed = f"{scaled:+.{d}f}"
                if fmt_signed in text:
                    return True
    return False


def _token_to_track(token_body: str) -> str | None:
    if token_body.startswith("H1_WITNESS_"):
        return "h1_witness"
    if token_body.startswith("H1_"):
        return "h1"
    if token_body.startswith("H2_"):
        return "h2"
    if token_body.startswith("H3B_"):
        return "h3b"
    if token_body.startswith("H3_"):
        return "h3"
    if token_body.startswith("H4_"):
        return "h4"
    return None


# ---------------------------------------------------------------------------
# 1. Pending Token Gate
# ---------------------------------------------------------------------------

def check_pending_tokens(
    docs: dict[str, str],
    allow_pending: set[str],
    report: VerifierReport,
) -> None:
    valid_re = re.compile(r"\[\[PENDING_([A-Z0-9_]+)\]\]")
    loose_re = re.compile(r"\[\[PENDING[^\n\]]*\]?\]?")
    unallowed = 0
    total = 0

    for rel_name, text in docs.items():
        for ln_no, line in _strip_fenced_code(text):
            for m in loose_re.finditer(line):
                raw = m.group(0)
                if raw == "[[PENDING_*]]":
                    continue
                if not valid_re.fullmatch(raw):
                    report.fail(f"{rel_name}:{ln_no}: malformed pending token {raw!r}")
                    unallowed += 1
            for m in valid_re.finditer(line):
                body = m.group(1)
                total += 1
                track = _token_to_track(body)
                if track is None:
                    report.fail(f"{rel_name}:{ln_no}: unknown pending token prefix [[PENDING_{body}]]")
                    unallowed += 1
                elif track not in allow_pending:
                    report.fail(
                        f"{rel_name}:{ln_no}: disallowed pending token [[PENDING_{body}]] "
                        f"(track '{track}' not in --allow-pending)"
                    )
                    unallowed += 1
                else:
                    report.pending_counts[track] += 1

    if unallowed == 0:
        if total == 0:
            report.ok("Pending-token gate: 0 [[PENDING_*]] tokens remain (strict release ready)")
        else:
            breakdown = ", ".join(f"{k}={v}" for k, v in sorted(report.pending_counts.items()))
            report.ok(f"Pending-token gate: {total} allowed pending tokens ({breakdown}); 0 disallowed")


# ---------------------------------------------------------------------------
# 2. Manifest SHA-256 Parity
# ---------------------------------------------------------------------------

def check_manifest_sha256(
    repo_root: Path,
    allow_pending: set[str],
    report: VerifierReport,
) -> dict[str, Any]:
    results_dir = repo_root / "results" / "phase2"
    manifest_path = results_dir / "manifest_sha256.json"
    if not manifest_path.is_file():
        report.fail("Missing results/phase2/manifest_sha256.json")
        return {}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        report.fail("results/phase2/manifest_sha256.json missing 'artifacts' object")
        return manifest

    if manifest.get("n_artifacts") != len(artifacts):
        report.fail(
            f"manifest_sha256.json n_artifacts={manifest.get('n_artifacts')} != len(artifacts)={len(artifacts)}"
        )

    analyzer_ok = True
    analyzer_path = repo_root / "experiments" / "phase2" / "analyze_and_plot.py"
    if analyzer_path.is_file() and manifest.get("analyzer_script_sha256"):
        actual_analyzer = _sha256(analyzer_path)
        if actual_analyzer != manifest["analyzer_script_sha256"]:
            analyzer_ok = False
            msg = (
                f"manifest_sha256.json analyzer_script_sha256 differs from current disk "
                f"(disk={actual_analyzer[:16]} != manifest={manifest['analyzer_script_sha256'][:16]}; "
                f"re-run analyze_and_plot.py before final strict release)"
            )
            if allow_pending:
                report.warn(msg)
            else:
                report.fail(msg)

    verified = 0
    for rel_art, meta in sorted(artifacts.items()):
        art_path = results_dir / rel_art
        if not art_path.is_file():
            report.fail(f"manifest_sha256.json references missing file: results/phase2/{rel_art}")
            continue
        raw = art_path.read_bytes()
        if len(raw) != meta.get("bytes"):
            report.fail(f"results/phase2/{rel_art}: byte size {len(raw)} != manifest {meta.get('bytes')}")
            continue
        digest = hashlib.sha256(raw).hexdigest()
        if digest != meta.get("sha256"):
            report.fail(f"results/phase2/{rel_art}: sha256 {digest} != manifest {meta.get('sha256')}")
            continue
        verified += 1

    # Ensure every committed *.json in results/phase2/ is tracked in manifest_sha256.json
    untracked = 0
    for p in sorted(results_dir.glob("*.json")):
        if p.name == "manifest_sha256.json":
            continue
        if p.name not in artifacts:
            report.fail(f"Untracked manifest artifact results/phase2/{p.name} missing from manifest_sha256.json")
            untracked += 1

    if verified == len(artifacts) and untracked == 0:
        suffix = " + analyzer script verified" if analyzer_ok else " verified (analyzer script modified during pending phase)"
        report.ok(f"Manifest SHA-256 parity: {verified}/{len(artifacts)} artifacts{suffix}")
    return manifest


# ---------------------------------------------------------------------------
# 3. Manifest-to-Document Numeric Verification
# ---------------------------------------------------------------------------

def _verify_w0_w1_and_digests(
    repo_root: Path,
    paper_text: str,
    manifest: dict[str, Any],
    report: VerifierReport,
) -> None:
    results_dir = repo_root / "results" / "phase2"
    w0_path = results_dir / "w0_preflight_receipt.json"
    w1_path = results_dir / "w1_corpora_manifest.json"
    if not w0_path.is_file() or not w1_path.is_file():
        report.fail("Missing w0_preflight_receipt.json or w1_corpora_manifest.json")
        return

    w0 = json.loads(w0_path.read_text(encoding="utf-8"))
    w1 = json.loads(w1_path.read_text(encoding="utf-8"))

    required_w0_tokens = [
        str(w0["vram_gb"]),
        f"{w0['checks']['minicheck_seq2seq']['p_supported']:.5f}",
        f"{w0['checks']['minicheck_seq2seq']['p_contradicted']:.5f}",
        str(w0["gpu"]),
        str(w0["elapsed_seconds"]),
    ]
    for tok in required_w0_tokens:
        if tok not in paper_text:
            report.fail(f"paper/redraft_geometry.md missing verified W0 preflight token: {tok!r}")

    h1_m = w1["h1_mutation_bench_v2"]
    h2_m = w1["h2_120_families"]
    h3_m = w1["h3_raid_panel"]
    required_w1_tokens = [
        f"{h1_m['total_pairs']:,}",
        f"{h1_m['dev_pairs']:,}",
        f"{h1_m['test_pairs']:,}",
        str(h1_m["dev_noncopy_positives"]),
        h1_m["jsonl_sha256"][:16],
        str(h2_m["total_families"]),
        str(h2_m["a5_mean_abs_word_diff"]),
        h2_m["jsonl_sha256"][:16],
        str(h3_m["total_source_id_families"]),
        f"{h3_m['total_intact_docs']:,}",
        str(h3_m["permuted_controls"]),
        h3_m["raid_jsonl_sha256"][:16],
        h3_m["raid_perm_jsonl_sha256"][:16],
    ]
    for tok in required_w1_tokens:
        if tok not in paper_text:
            report.fail(f"paper/redraft_geometry.md missing verified W1 corpus token: {tok!r}")

    # Verify committed manifest SHA-256 strings in §6 table match manifest_sha256.json
    for art_name, meta in sorted((manifest.get("artifacts") or {}).items()):
        if art_name.endswith(".json"):
            if meta["sha256"] not in paper_text:
                report.fail(f"paper/redraft_geometry.md missing exact SHA-256 for {art_name}: {meta['sha256']}")
            if str(meta["bytes"]) not in paper_text:
                report.fail(f"paper/redraft_geometry.md missing exact byte count for {art_name}: {meta['bytes']}")

    manifest_path = results_dir / "manifest_sha256.json"
    if manifest_path.is_file():
        m_raw = manifest_path.read_bytes()
        m_sha = hashlib.sha256(m_raw).hexdigest()
        if m_sha not in paper_text:
            report.fail(f"paper/redraft_geometry.md missing exact SHA-256 for manifest_sha256.json: {m_sha}")
        if str(len(m_raw)) not in paper_text:
            report.fail(f"paper/redraft_geometry.md missing exact byte count for manifest_sha256.json: {len(m_raw)}")

    report.ok("W0/W1 receipts & committed SHA-256 digests verified in paper/redraft_geometry.md")


def _verify_h1_tables_and_claims(
    repo_root: Path,
    docs: dict[str, str],
    allow_pending: set[str],
    report: VerifierReport,
) -> None:
    h1_path = repo_root / "results" / "phase2" / "h1_verifier_blindspots.json"
    if not h1_path.is_file():
        report.fail("Missing results/phase2/h1_verifier_blindspots.json")
        return

    h1 = json.loads(h1_path.read_text(encoding="utf-8"))
    systems = h1["systems"]
    cos_sum = h1["cosine_6_encoder_blindspot_summary"]
    h1a_auroc = h1["h1a_paired_bootstrap_auroc"]
    h1a_rec = h1["h1a_paired_bootstrap_recall_at_5fpr"]
    h1b = h1["h1b_bidirectional_vs_oneway_recall"]

    checked_system_rows = 0
    checked_h1a_rows = 0
    checked_h1b_rows = 0
    checked_per_class_rows = 0

    for doc_name, text in docs.items():
        if doc_name == "JOURNAL.md":
            continue
        tables = _extract_tables(text)
        for tbl in tables:
            hdrs_low = [h.lower() for h in tbl["headers"]]
            hdr_joined = " | ".join(hdrs_low)

            # 1) Table 1: Overall H1 Systems Comparison
            if "test auroc" in hdr_joined and "test fnr" in hdr_joined and "test recall" in hdr_joined:
                for ln_no, _, cells in tbl["rows"]:
                    if len(cells) < 7:
                        continue
                    skey = next((k for k in H1_SYSTEM_KEYS if k in cells[0]), None)
                    if skey is None:
                        report.fail(f"{doc_name}:{ln_no}: unrecognized H1 system row {cells[0]!r}")
                        continue
                    ev = systems[skey]
                    ctx = f"{doc_name}:{ln_no} ({skey})"
                    _assert_close(report, f"{ctx} Test AUROC", _extract_first_float(cells[2]), ev["test_overall_auroc"], 0.00055)
                    ci = _extract_ci_pair(cells[3])
                    if ci is None:
                        report.fail(f"{ctx}: missing 95% CI pair in {cells[3]!r}")
                    else:
                        _assert_close(report, f"{ctx} CI lo", ci[0], ev["test_overall_auroc_ci95"][0], 0.00055)
                        _assert_close(report, f"{ctx} CI hi", ci[1], ev["test_overall_auroc_ci95"][1], 0.00055)
                    _assert_close(report, f"{ctx} Test FNR%", _extract_first_float(cells[4]), 100.0 * ev["test_overall_fnr"], 0.015)
                    _assert_close(report, f"{ctx} Test Recall%", _extract_first_float(cells[5]), 100.0 * ev["test_overall_recall"], 0.015)
                    _assert_close(report, f"{ctx} Test FPR%", _extract_first_float(cells[6]), 100.0 * ev["test_realized_fpr"], 0.015)
                    if len(cells) >= 8 and skey in cos_sum:
                        _assert_close(
                            report,
                            f"{ctx} Mean 8-Class FNR%",
                            _extract_first_float(cells[7]),
                            100.0 * cos_sum[skey]["mean_controlled_8class_fnr"],
                            0.015,
                        )
                    checked_system_rows += 1

            # 2) Table 2: H1a Holm-Bonferroni Paired Bootstrap Contrasts
            elif "baseline contrasted" in hdr_joined and "auroc" in hdr_joined and "recall" in hdr_joined:
                for ln_no, _, cells in tbl["rows"]:
                    if len(cells) < 7:
                        continue
                    bkey = next((k for k in H1_SYSTEM_KEYS if k in cells[0]), None)
                    if bkey is None:
                        report.fail(f"{doc_name}:{ln_no}: unrecognized H1a baseline {cells[0]!r}")
                        continue
                    pair_key = f"redraft_verify_v2_hard_min__vs__{bkey}"
                    if pair_key not in h1a_auroc or pair_key not in h1a_rec:
                        report.fail(f"{doc_name}:{ln_no}: missing key {pair_key} in h1_verifier_blindspots.json")
                        continue
                    ea = h1a_auroc[pair_key]
                    er = h1a_rec[pair_key]
                    ctx = f"{doc_name}:{ln_no} ({pair_key})"
                    _assert_close(report, f"{ctx} dAUROC", _extract_first_float(cells[1]), ea["delta_auroc"], 0.00055)
                    ci_a = _extract_ci_pair(cells[2])
                    if ci_a is None:
                        report.fail(f"{ctx}: missing AUROC CI")
                    else:
                        _assert_close(report, f"{ctx} AUROC CI lo", ci_a[0], ea["ci95"][0], 0.00055)
                        _assert_close(report, f"{ctx} AUROC CI hi", ci_a[1], ea["ci95"][1], 0.00055)
                    _assert_close(report, f"{ctx} pHolm AUROC", _extract_first_float(cells[3]), ea["holm_adjusted_p_value"], 0.00055)
                    _assert_close(report, f"{ctx} dRecall pp", _extract_first_float(cells[4]), 100.0 * er["mean_difference"], 0.015)
                    ci_r = _extract_ci_pair(cells[5])
                    if ci_r is None:
                        report.fail(f"{ctx}: missing Recall CI")
                    else:
                        _assert_close(report, f"{ctx} Recall CI lo", ci_r[0], 100.0 * er["ci95"][0], 0.015)
                        _assert_close(report, f"{ctx} Recall CI hi", ci_r[1], 100.0 * er["ci95"][1], 0.015)
                    _assert_close(report, f"{ctx} pHolm Recall", _extract_first_float(cells[6]), er["holm_adjusted_p_value"], 0.00055)
                    checked_h1a_rows += 1

            # 3) Table 3: H1b Bidirectional vs One-Way
            elif "one-way recall" in hdr_joined and "bidirectional" in hdr_joined:
                backbone_map = {
                    "deberta": "deberta_nli",
                    "minicheck": "minicheck",
                    "roberta": "roberta_nli",
                }
                for ln_no, _, cells in tbl["rows"]:
                    if len(cells) < 8:
                        continue
                    c0_low = cells[0].lower()
                    c1_low = cells[1].lower()
                    prefix = next((v for k, v in backbone_map.items() if k in c0_low), None)
                    stratum = "required_claim_omission" if "omission" in c1_low else ("overall" if "overall" in c1_low else None)
                    if prefix is None or stratum is None:
                        report.fail(f"{doc_name}:{ln_no}: unrecognized H1b row {cells[0]!r} / {cells[1]!r}")
                        continue
                    hkey = f"{prefix}_bidir_worst__vs__{prefix}_doc_oneway__{stratum}"
                    ev = h1b.get(hkey)
                    if ev is None:
                        report.fail(f"{doc_name}:{ln_no}: missing H1b key {hkey}")
                        continue
                    ctx = f"{doc_name}:{ln_no} ({hkey})"
                    _assert_close(report, f"{ctx} oneway%", _extract_first_float(cells[2]), 100.0 * ev["baseline_mean"], 0.015)
                    _assert_close(report, f"{ctx} bidir%", _extract_first_float(cells[3]), 100.0 * ev["candidate_mean"], 0.015)
                    _assert_close(report, f"{ctx} delta pp", _extract_first_float(cells[4]), 100.0 * ev["mean_difference"], 0.015)
                    ci = _extract_ci_pair(cells[5])
                    if ci is None:
                        report.fail(f"{ctx}: missing H1b CI")
                    else:
                        _assert_close(report, f"{ctx} CI lo", ci[0], 100.0 * ev["ci95"][0], 0.015)
                        _assert_close(report, f"{ctx} CI hi", ci[1], 100.0 * ev["ci95"][1], 0.015)
                    _assert_close(report, f"{ctx} pHolm", _extract_first_float(cells[6]), ev["holm_adjusted_p_value"], 0.00055)
                    expected_rej = "yes" if ev["holm_rejected_005"] else "no"
                    if cells[7].strip().lower() != expected_rej:
                        report.fail(f"{ctx}: Holm reject observed={cells[7]!r} expected={expected_rej!r}")
                    checked_h1b_rows += 1

            # 4) Table 4: Per-Class Machine-Gated vs Diagnostic-Only (paper & README)
            elif ("corruption stratum" in hdr_joined or "corruption class" in hdr_joined) and "gate status" in hdr_joined:
                col_idx = {h: idx for idx, h in enumerate(hdrs_low)}
                for ln_no, _, cells in tbl["rows"]:
                    cls = next((c for c in H1_CORRUPTION_CLASSES if c in cells[0]), None)
                    if cls is None:
                        report.fail(f"{doc_name}:{ln_no}: unrecognized corruption class {cells[0]!r}")
                        continue
                    hm_cls = systems["redraft_verify_v2_hard_min"]["per_class"][cls]
                    q4_cls = systems["cosine_qwen3_embed_4b"]["per_class"][cls]
                    db_cls = systems["deberta_nli_bidir_worst"]["per_class"][cls]
                    ctx = f"{doc_name}:{ln_no} ({cls})"

                    for h_text, idx in col_idx.items():
                        if idx >= len(cells):
                            continue
                        val = cells[idx]
                        if "test $n$" in h_text or h_text == "test n":
                            _assert_close(report, f"{ctx} n", _extract_first_float(val), float(hm_cls["n_corrupted"]), 0.01)
                        elif "qwen3" in h_text and "fnr" in h_text:
                            _assert_close(report, f"{ctx} qwen4b FNR%", _extract_first_float(val), 100.0 * q4_cls["fnr_at_threshold"], 0.015)
                        elif "deberta" in h_text and "fnr" in h_text:
                            _assert_close(report, f"{ctx} deberta FNR%", _extract_first_float(val), 100.0 * db_cls["fnr_at_threshold"], 0.015)
                        elif "hard_min" in h_text and "auroc" in h_text:
                            _assert_close(report, f"{ctx} hard_min AUROC", _extract_first_float(val), hm_cls["auroc_vs_positives"], 0.00055)
                        elif "hard_min" in h_text and "fnr" in h_text:
                            _assert_close(report, f"{ctx} hard_min FNR%", _extract_first_float(val), 100.0 * hm_cls["fnr_at_threshold"], 0.015)
                        elif "hard_min" in h_text and "recall" in h_text:
                            _assert_close(report, f"{ctx} hard_min Recall%", _extract_first_float(val), 100.0 * hm_cls["recall_at_threshold"], 0.015)
                        elif "gate status" in h_text:
                            expected_gate = hm_cls["gate_status"]
                            if expected_gate not in val:
                                report.fail(f"{ctx}: gate_status observed={val!r} expected={expected_gate!r}")
                    checked_per_class_rows += 1

    # Verify positive-strata FPR values cited in paper prose
    paper = docs["paper/redraft_geometry.md"]
    hm_pc = systems["redraft_verify_v2_hard_min"]["per_class"]
    for pos_key in ("faithful_positive_paws", "faithful_positive_paraphrase", "exact_copy_sanity", "faithful_positive_wikibio"):
        pct_str = f"{100.0 * hm_pc[pos_key]['fpr_at_threshold']:.2f}%"
        if pct_str not in paper:
            report.fail(f"paper/redraft_geometry.md missing verified positive-stratum FPR {pos_key}={pct_str}")

    if checked_system_rows < len(H1_SYSTEM_KEYS):
        report.fail(f"Expected >= {len(H1_SYSTEM_KEYS)} H1 system table rows verified, got {checked_system_rows}")
    if checked_h1a_rows < len(h1a_auroc):
        report.fail(f"Expected >= {len(h1a_auroc)} H1a bootstrap rows verified, got {checked_h1a_rows}")
    if checked_h1b_rows < len(h1b):
        report.fail(f"Expected >= {len(h1b)} H1b bidirectional rows verified, got {checked_h1b_rows}")
    if checked_per_class_rows < len(H1_CORRUPTION_CLASSES) * 2:
        report.fail(
            f"Expected >= {len(H1_CORRUPTION_CLASSES) * 2} H1 per-class rows verified (paper + README), "
            f"got {checked_per_class_rows}"
        )

    # Check H1 Witness if not allowed pending
    if "h1_witness" not in allow_pending:
        wk = h1.get("witness_kill_criterion_10pp") or {}
        wk_by_base = h1.get("witness_kill_criterion_10pp_by_base") or {}
        wk_lin = wk_by_base.get("redraft_verify_v2_witness_free") or {}
        readme = docs["README.md"]

        if not wk:
            report.fail("h1_witness is not pending, but witness_kill_criterion_10pp is empty in h1_verifier_blindspots.json")
        else:
            for mkey in H1_WITNESS_MODELS:
                if mkey not in wk:
                    report.fail(f"h1_verifier_blindspots.json missing witness_kill_criterion_10pp[{mkey!r}]")
                if mkey not in wk_lin:
                    report.fail(f"h1_verifier_blindspots.json missing witness_kill_criterion_10pp_by_base['redraft_verify_v2_witness_free'][{mkey!r}]")

            checked_witness_primary = 0
            checked_witness_ablation = 0
            paper_tables = _extract_tables(paper)
            for tbl in paper_tables:
                hdrs_low = [h.lower() for h in tbl["headers"]]
                hdr_joined = " | ".join(hdrs_low)

                # Table 4b: Primary H1 Witness Kill-Criterion Evaluation (hard_min base)
                if "witness model" in hdr_joined and "kill gate" in hdr_joined and "recommendation" in hdr_joined:
                    for ln_no, _, cells in tbl["rows"]:
                        if len(cells) < 10:
                            continue
                        c0_low = cells[0].lower()
                        mkey = "qwen3_14b" if "qwen3-14b" in c0_low or "qwen3_14b" in c0_low else (
                            "mistral_7b" if "mistral-7b" in c0_low or "mistral_7b" in c0_low else None
                        )
                        if mkey is None or mkey not in wk:
                            report.fail(f"paper/redraft_geometry.md:{ln_no}: unrecognized H1 witness model row {cells[0]!r}")
                            continue
                        winfo = wk[mkey]
                        fused_key = winfo["fused_system_key"]
                        fev = systems[fused_key]
                        fcert = fev["per_class"]["certainty_inflation"]
                        cboot = winfo["certainty_inflation_bootstrap"]
                        oboot = winfo["overall_recall_bootstrap"]
                        ctx = f"paper/redraft_geometry.md:{ln_no} (H1 witness {mkey})"

                        _assert_close(report, f"{ctx} base cert%", _extract_first_float(cells[1]), 100.0 * winfo["witness_free_certainty_recall"], 0.015)
                        _assert_close(report, f"{ctx} +witness cert%", _extract_first_float(cells[2]), 100.0 * winfo["plus_witness_certainty_recall"], 0.015)
                        _assert_close(report, f"{ctx} cert FNR%", _extract_first_float(cells[3]), 100.0 * fcert["fnr_at_threshold"], 0.015)
                        if fcert["gate_status"] not in cells[3]:
                            report.fail(f"{ctx}: certainty gate_status observed={cells[3]!r} expected={fcert['gate_status']!r}")
                        _assert_close(report, f"{ctx} delta cert pp", _extract_first_float(cells[4]), winfo["delta_certainty_inflation_recall_pp"], 0.015)
                        ci_c = _extract_ci_pair(cells[4])
                        if ci_c is None:
                            report.fail(f"{ctx}: missing certainty delta 95% CI in {cells[4]!r}")
                        else:
                            _assert_close(report, f"{ctx} cert CI lo", ci_c[0], 100.0 * cboot["ci95"][0], 0.015)
                            _assert_close(report, f"{ctx} cert CI hi", ci_c[1], 100.0 * cboot["ci95"][1], 0.015)
                        p_cert_nums = _extract_all_floats(cells[5])
                        _assert_close(report, f"{ctx} cert p", p_cert_nums[0] if p_cert_nums else None, cboot["two_sided_p_value"], 0.00055)
                        if cboot.get("holm_adjusted_p_value") is not None and len(p_cert_nums) >= 2:
                            _assert_close(report, f"{ctx} cert p_Holm", p_cert_nums[1], cboot["holm_adjusted_p_value"], 0.00055)
                        ov_nums = _extract_all_floats(cells[6])
                        if len(ov_nums) < 3:
                            report.fail(f"{ctx}: expected pooled delta, equal-family delta, and p in {cells[6]!r}")
                        else:
                            _assert_close(report, f"{ctx} delta overall pooled pp", ov_nums[0], winfo["delta_overall_recall_pp"], 0.015)
                            _assert_close(report, f"{ctx} delta overall eq-fam pp", ov_nums[1], 100.0 * oboot["mean_difference"], 0.015)
                            _assert_close(report, f"{ctx} overall p", ov_nums[2], oboot["two_sided_p_value"], 0.00055)
                            if oboot.get("holm_adjusted_p_value") is not None and len(ov_nums) >= 4:
                                _assert_close(report, f"{ctx} overall p_Holm", ov_nums[3], oboot["holm_adjusted_p_value"], 0.00055)
                        au_nums = _extract_all_floats(cells[7])
                        if len(au_nums) < 2:
                            report.fail(f"{ctx}: expected AUROC and Test FPR% in {cells[7]!r}")
                        else:
                            _assert_close(report, f"{ctx} +witness AUROC", au_nums[0], fev["test_overall_auroc"], 0.00055)
                            _assert_close(report, f"{ctx} +witness Test FPR%", au_nums[1], 100.0 * fev["test_realized_fpr"], 0.015)
                        exp_gate = "pass" if winfo.get("kill_criterion_passed") else "fail"
                        if exp_gate not in cells[8].lower():
                            report.fail(f"{ctx}: kill gate observed={cells[8]!r} expected={exp_gate.upper()!r}")
                        if winfo["recommendation"] not in cells[9]:
                            report.fail(f"{ctx}: recommendation observed={cells[9]!r} expected={winfo['recommendation']!r}")
                        checked_witness_primary += 1

                # Table 4c: Linear Witness Ablations & Standalone Witness Baselines
                elif "witness / ablation system" in hdr_joined and "certainty recall" in hdr_joined:
                    for ln_no, _, cells in tbl["rows"]:
                        if len(cells) < 9:
                            continue
                        skey = next((k for k in H1_WITNESS_ABLATION_KEYS if k in cells[0]), None)
                        if skey is None or skey not in systems:
                            report.fail(f"paper/redraft_geometry.md:{ln_no}: unrecognized H1 witness ablation row {cells[0]!r}")
                            continue
                        ev = systems[skey]
                        cert = ev["per_class"]["certainty_inflation"]
                        ctx = f"paper/redraft_geometry.md:{ln_no} ({skey})"
                        _assert_close(report, f"{ctx} Overall AUROC", _extract_first_float(cells[1]), ev["test_overall_auroc"], 0.00055)
                        ci = _extract_ci_pair(cells[2])
                        if ci is None:
                            report.fail(f"{ctx}: missing 95% CI pair in {cells[2]!r}")
                        else:
                            _assert_close(report, f"{ctx} CI lo", ci[0], ev["test_overall_auroc_ci95"][0], 0.00055)
                            _assert_close(report, f"{ctx} CI hi", ci[1], ev["test_overall_auroc_ci95"][1], 0.00055)
                        _assert_close(report, f"{ctx} Overall FNR%", _extract_first_float(cells[3]), 100.0 * ev["test_overall_fnr"], 0.015)
                        _assert_close(report, f"{ctx} Overall Recall%", _extract_first_float(cells[4]), 100.0 * ev["test_overall_recall"], 0.015)
                        _assert_close(report, f"{ctx} Test FPR%", _extract_first_float(cells[5]), 100.0 * ev["test_realized_fpr"], 0.015)
                        _assert_close(report, f"{ctx} Certainty Recall%", _extract_first_float(cells[6]), 100.0 * cert["recall_at_threshold"], 0.015)
                        if skey.startswith("redraft_verify_v2_plus_witness_"):
                            mkey = skey.replace("redraft_verify_v2_plus_witness_", "", 1)
                            lin_info = wk_lin.get(mkey) or {}
                            _assert_close(
                                report,
                                f"{ctx} linear delta cert pp",
                                _extract_first_float(cells[7]),
                                lin_info["delta_certainty_inflation_recall_pp"],
                                0.015,
                            )
                        if cert["gate_status"] not in cells[8]:
                            report.fail(f"{ctx}: certainty gate_status observed={cells[8]!r} expected={cert['gate_status']!r}")
                        checked_witness_ablation += 1

            # Verify required witness calibration tokens & headline claims in BOTH paper and README
            for dname, dtext in (("paper/redraft_geometry.md", paper), ("README.md", readme)):
                if "dev_q95_logit_centered" not in dtext:
                    report.fail(f"{dname}: missing H1 witness calibration mode 'dev_q95_logit_centered'")
                for mkey in H1_WITNESS_MODELS:
                    winfo = wk[mkey]
                    fev = systems[winfo["fused_system_key"]]
                    delta_cert = f"{winfo['delta_certainty_inflation_recall_pp']:+.2f}"
                    plus_cert = f"{100.0 * winfo['plus_witness_certainty_recall']:.2f}%"
                    auroc_str = f"{fev['test_overall_auroc']:.4f}"
                    rec = winfo["recommendation"]
                    for lbl, tok in (
                        ("delta certainty pp", delta_cert),
                        ("plus-witness certainty recall", plus_cert),
                        ("plus-witness AUROC", auroc_str),
                        ("recommendation", rec),
                    ):
                        if tok not in dtext:
                            report.fail(f"{dname}: missing H1 witness {mkey} {lbl} ({tok!r})")
                    lin_info = wk_lin[mkey]
                    lin_delta = f"{lin_info['delta_certainty_inflation_recall_pp']:+.2f}"
                    if lin_delta not in dtext:
                        report.fail(f"{dname}: missing H1 linear witness {mkey} delta ({lin_delta!r})")

            # Verify fig1 exists on disk (.png/.svg/.pdf) and is linked in BOTH paper and README
            fig_dir = repo_root / "results" / "phase2" / "figures"
            fig1_stem = "fig1_h1_cosine_vs_bidir_blindspots"
            for ext in (".png", ".svg", ".pdf"):
                if not (fig_dir / f"{fig1_stem}{ext}").is_file():
                    report.fail(f"Missing Track H1 figure on disk: results/phase2/figures/{fig1_stem}{ext}")
            for dname, dtext in (("paper/redraft_geometry.md", paper), ("README.md", readme)):
                if f"{fig1_stem}.png" not in dtext:
                    report.fail(f"{dname}: missing link to {fig1_stem}.png")

            if checked_witness_primary < len(H1_WITNESS_MODELS):
                report.fail(
                    f"Expected >= {len(H1_WITNESS_MODELS)} H1 primary witness rows verified in paper/redraft_geometry.md, "
                    f"got {checked_witness_primary}"
                )
            if checked_witness_ablation < len(H1_WITNESS_ABLATION_KEYS):
                report.fail(
                    f"Expected >= {len(H1_WITNESS_ABLATION_KEYS)} H1 witness ablation/standalone rows verified in paper/redraft_geometry.md, "
                    f"got {checked_witness_ablation}"
                )
            if checked_witness_primary >= len(H1_WITNESS_MODELS) and checked_witness_ablation >= len(H1_WITNESS_ABLATION_KEYS):
                report.ok(
                    f"H1 witness verification: {checked_witness_primary} primary kill-criterion rows, "
                    f"{checked_witness_ablation} linear-ablation/standalone rows, README claims & fig1 links matched verbatim"
                )

    report.ok(
        f"H1 manifest verification: {checked_system_rows} system rows, {checked_h1a_rows} H1a contrasts, "
        f"{checked_h1b_rows} H1b contrasts, {checked_per_class_rows} per-class rows matched verbatim"
    )


def _verify_h3_tables_and_claims(
    repo_root: Path,
    docs: dict[str, str],
    allow_pending: set[str],
    report: VerifierReport,
) -> None:
    results_dir = repo_root / "results" / "phase2"
    h3_path = results_dir / "h3_trajectory_geometry.json"
    if not h3_path.is_file():
        report.fail("Track H3 is not in --allow-pending, but results/phase2/h3_trajectory_geometry.json is missing")
        return

    h3 = json.loads(h3_path.read_text(encoding="utf-8"))
    paper = docs["paper/redraft_geometry.md"]
    readme = docs["README.md"]

    h3a = h3.get("h3a_coherence") or {}
    probes = h3a.get("probes_by_encoder") or {}
    b2_tests = h3a.get("b2_vs_b0b1_paired_bootstrap_holm") or {}
    full_tests = h3a.get("b0b1b2_vs_b0b1_paired_bootstrap_holm") or {}
    seg = h3a.get("segmentation_4regime_ablation") or {}
    ctx_perm = h3a.get("frozen_vs_reencoded_contextual_permutation") or {}
    null_z = h3a.get("matched_null_z_summary") or {}

    h3b = h3.get("h3b_cross_encoder_and_prose") or {}
    align_pairs = h3b.get("cross_encoder_alignment_pairs") or {}

    h3c = h3.get("h3c_gtcl_random_vs_ood") or {}
    ood_collapse = h3c.get("ood_auroc_collapse_summary") or {}
    ood_full = h3c.get("strict_source_id_domain_ood") or {}

    # 1) Gate 4 h3a_passed status in both paper and README
    h3a_passed = bool(h3a.get("h3a_passed"))
    expected_flag = "h3a_passed = true" if h3a_passed else "h3a_passed = false"
    alt_flag = "h3a_passed=true" if h3a_passed else "h3a_passed=false"
    for dname, dtext in (("paper/redraft_geometry.md", paper), ("README.md", readme)):
        if expected_flag not in dtext and alt_flag not in dtext:
            report.fail(f"{dname}: missing verified H3a gate status {expected_flag!r}")

    # 2) Parse and verify H3a, segmentation, and H3c tables in paper & README
    checked_h3a_paper = 0
    checked_h3a_readme = 0
    checked_seg_paper = 0
    checked_h3c_paper = 0
    checked_h3c_readme = 0

    for doc_name, text in (("paper/redraft_geometry.md", paper), ("README.md", readme)):
        for tbl in _extract_tables(text):
            hdrs_low = [h.lower() for h in tbl["headers"]]
            hdr_joined = " | ".join(hdrs_low)

            # Paper Table 5: H3a Discourse Coherence Probes
            if "b0` auroc" in hdr_joined and "b0+b1` auroc" in hdr_joined and "b0+b1+b2` auroc" in hdr_joined:
                for ln_no, _, cells in tbl["rows"]:
                    if len(cells) < 8:
                        continue
                    enc = next((e for e in H3_ALL_ENCODERS if e in cells[0]), None)
                    if enc is None:
                        report.fail(f"{doc_name}:{ln_no}: unrecognized H3a encoder row {cells[0]!r}")
                        continue
                    ep = probes[enc]
                    tb2 = b2_tests[enc]
                    tfull = full_tests[enc]
                    ctx = f"{doc_name}:{ln_no} (H3a {enc})"
                    _assert_close(report, f"{ctx} B0", _extract_first_float(cells[1]), ep["B0"]["auroc"], 0.00055)
                    _assert_close(report, f"{ctx} B0+B1", _extract_first_float(cells[2]), ep["B0+B1"]["auroc"], 0.00055)
                    _assert_close(report, f"{ctx} B2", _extract_first_float(cells[3]), ep["B2"]["auroc"], 0.00055)
                    ci_b2 = _extract_ci_pair(cells[3])
                    if ci_b2 is None:
                        report.fail(f"{ctx}: missing B2 95% CI in {cells[3]!r}")
                    else:
                        _assert_close(report, f"{ctx} B2 CI lo", ci_b2[0], ep["B2"]["ci95"][0], 0.00055)
                        _assert_close(report, f"{ctx} B2 CI hi", ci_b2[1], ep["B2"]["ci95"][1], 0.00055)
                    _assert_close(report, f"{ctx} B0+B1+B2", _extract_first_float(cells[4]), ep["B0+B1+B2"]["auroc"], 0.00055)
                    ci_full = _extract_ci_pair(cells[4])
                    if ci_full is None:
                        report.fail(f"{ctx}: missing B0+B1+B2 95% CI in {cells[4]!r}")
                    else:
                        _assert_close(report, f"{ctx} B0+B1+B2 CI lo", ci_full[0], ep["B0+B1+B2"]["ci95"][0], 0.00055)
                        _assert_close(report, f"{ctx} B0+B1+B2 CI hi", ci_full[1], ep["B0+B1+B2"]["ci95"][1], 0.00055)
                    _assert_close(report, f"{ctx} delta B2", _extract_first_float(cells[5]), tb2["delta_auroc"], 0.00055)
                    _assert_close(report, f"{ctx} delta Full", _extract_first_float(cells[6]), tfull["delta_auroc"], 0.00055)
                    pvals = _extract_all_floats(cells[7])
                    if len(pvals) < 2:
                        report.fail(f"{ctx}: expected two Holm p-values in {cells[7]!r}")
                    else:
                        _assert_close(report, f"{ctx} pHolm B2", pvals[0], tb2["holm_adjusted_p_value"], 0.00055)
                        _assert_close(report, f"{ctx} pHolm Full", pvals[1], tfull["holm_adjusted_p_value"], 0.00055)
                    checked_h3a_paper += 1

            # README Track H3 Highlight table (H3a + H3c combined)
            elif "h3a `b0+b1` auroc" in hdr_joined and "h3c `b0+b1+b2`" in hdr_joined:
                for ln_no, _, cells in tbl["rows"]:
                    if len(cells) < 7:
                        continue
                    c0 = cells[0]
                    if "multi_encoder" in c0:
                        ctx = f"{doc_name}:{ln_no} (H3 multi_encoder B4)"
                        _assert_close(report, f"{ctx} H3a B4", _extract_first_float(cells[3]), probes["multi_encoder"]["B4"]["auroc"], 0.00055)
                        h3c_nums = _extract_all_floats(cells[6])
                        exp = ood_collapse["multi_encoder__B4"]
                        if len(h3c_nums) < 3:
                            report.fail(f"{ctx}: expected rand/ood/delta in {cells[6]!r}")
                        else:
                            _assert_close(report, f"{ctx} H3c rand", h3c_nums[0], exp["random_auroc"], 0.00055)
                            _assert_close(report, f"{ctx} H3c ood", h3c_nums[1], exp["ood_auroc"], 0.00055)
                            _assert_close(report, f"{ctx} H3c delta", h3c_nums[2], exp["delta_ood_minus_random"], 0.00055)
                        checked_h3c_readme += 1
                        continue
                    enc = next((e for e in H3_ALL_ENCODERS if e in c0), None)
                    if enc is None:
                        report.fail(f"{doc_name}:{ln_no}: unrecognized README H3 row {c0!r}")
                        continue
                    ep = probes[enc]
                    tb2 = b2_tests[enc]
                    tfull = full_tests[enc]
                    ctx = f"{doc_name}:{ln_no} (README H3 {enc})"
                    _assert_close(report, f"{ctx} B0+B1", _extract_first_float(cells[1]), ep["B0+B1"]["auroc"], 0.00055)
                    _assert_close(report, f"{ctx} B2", _extract_first_float(cells[2]), ep["B2"]["auroc"], 0.00055)
                    _assert_close(report, f"{ctx} B0+B1+B2", _extract_first_float(cells[3]), ep["B0+B1+B2"]["auroc"], 0.00055)
                    deltas = _extract_all_floats(cells[4])
                    if len(deltas) < 2:
                        report.fail(f"{ctx}: expected B2 and Full delta AUROC in {cells[4]!r}")
                    else:
                        _assert_close(report, f"{ctx} delta B2", deltas[0], tb2["delta_auroc"], 0.00055)
                        _assert_close(report, f"{ctx} delta Full", deltas[1], tfull["delta_auroc"], 0.00055)
                    _assert_close(report, f"{ctx} pHolm", _extract_first_float(cells[5]), tb2["holm_adjusted_p_value"], 0.00055)
                    h3c_nums = _extract_all_floats(cells[6])
                    exp = ood_collapse[f"{enc}__B0+B1+B2"]
                    if len(h3c_nums) < 3:
                        report.fail(f"{ctx}: expected rand/ood/delta in {cells[6]!r}")
                    else:
                        _assert_close(report, f"{ctx} H3c rand", h3c_nums[0], exp["random_auroc"], 0.00055)
                        _assert_close(report, f"{ctx} H3c ood", h3c_nums[1], exp["ood_auroc"], 0.00055)
                        _assert_close(report, f"{ctx} H3c delta", h3c_nums[2], exp["delta_ood_minus_random"], 0.00055)
                    checked_h3a_readme += 1
                    checked_h3c_readme += 1

            # Paper Table 6: 4-Regime Segmentation Ablation
            elif "segmentation_4regime_ablation" in hdr_joined:
                for ln_no, _, cells in tbl["rows"]:
                    if len(cells) < 7:
                        continue
                    enc = next((e for e in H3_ALL_ENCODERS if e in cells[0]), None)
                    if enc is None:
                        report.fail(f"{doc_name}:{ln_no}: unrecognized segmentation encoder {cells[0]!r}")
                        continue
                    se = seg[enc]
                    ctx = f"{doc_name}:{ln_no} (H3 seg {enc})"
                    for col_i, reg in ((1, "sentence"), (2, "win_w32_s32"), (3, "win_w16_s16"), (4, "win_w32_s16")):
                        nums = _extract_all_floats(cells[col_i])
                        if len(nums) < 2:
                            report.fail(f"{ctx} {reg}: expected lag1 and gap in {cells[col_i]!r}")
                        else:
                            _assert_close(report, f"{ctx} {reg} lag1", nums[0], se[reg]["intact_lag1_mean"], 0.00055)
                            _assert_close(report, f"{ctx} {reg} gap", nums[1], se[reg]["lag1_gap_perm_minus_intact"], 0.00006)
                    exp_lag_pct = 100.0 * (se["win_w32_s16"]["intact_lag1_mean"] - se["win_w16_s16"]["intact_lag1_mean"]) / se["win_w16_s16"]["intact_lag1_mean"]
                    exp_gap_pct = 100.0 * (se["win_w32_s16"]["lag1_gap_perm_minus_intact"] - se["win_w16_s16"]["lag1_gap_perm_minus_intact"]) / se["win_w16_s16"]["lag1_gap_perm_minus_intact"]
                    _assert_close(report, f"{ctx} lag1 shift%", _extract_first_float(cells[5]), exp_lag_pct, 0.15)
                    _assert_close(report, f"{ctx} gap shift%", _extract_first_float(cells[6]), exp_gap_pct, 0.15)
                    checked_seg_paper += 1

            # Paper Table 7: H3c RAID GTCL Random vs Strict OOD Collapse
            elif "ood_auroc_collapse_summary" in hdr_joined:
                for ln_no, _, cells in tbl["rows"]:
                    if len(cells) < 6:
                        continue
                    ckey = next((k for k in sorted(ood_collapse.keys(), key=len, reverse=True) if f"`{k}`" in cells[0]), None)
                    if ckey is None:
                        report.fail(f"{doc_name}:{ln_no}: unrecognized H3c key in {cells[0]!r}")
                        continue
                    ev = ood_collapse[ckey]
                    ctx = f"{doc_name}:{ln_no} (H3c {ckey})"
                    _assert_close(report, f"{ctx} rand", _extract_first_float(cells[1]), ev["random_auroc"], 0.00055)
                    _assert_close(report, f"{ctx} ood", _extract_first_float(cells[2]), ev["ood_auroc"], 0.00055)
                    _assert_close(report, f"{ctx} delta", _extract_first_float(cells[3]), ev["delta_ood_minus_random"], 0.00055)
                    if ckey == "B0":
                        ood_rec = ood_full["B0"]
                    elif ckey.startswith("multi_encoder__"):
                        ood_rec = ood_full["multi_encoder"][ckey.split("__", 1)[1]]
                    else:
                        enc_k, fset_k = ckey.split("__", 1)
                        ood_rec = ood_full["by_encoder"][enc_k][fset_k]
                    _assert_close(report, f"{ctx} OOD raw", _extract_first_float(cells[4]), ood_rec["auroc_human_vs_ai_raw"], 0.00055)
                    _assert_close(report, f"{ctx} OOD para", _extract_first_float(cells[5]), ood_rec["auroc_human_vs_ai_paraphrase"], 0.00055)
                    checked_h3c_paper += 1

    # 3) Verify multi-encoder B3 & B4 coherence AUROCs in paper
    for fset in ("B3", "B4"):
        me = (probes.get("multi_encoder") or {}).get(fset) or {}
        if me.get("auroc") is not None and f"{float(me['auroc']):.4f}" not in paper:
            report.fail(f"paper/redraft_geometry.md missing H3a multi_encoder {fset} AUROC ({float(me['auroc']):.4f})")

    # 4) Verify re-encoded contextual permutation & matched-null Z-scores in paper
    for enc in ("bge_m3", "modernbert_embed", "qwen3_embed_06b"):
        ce = ctx_perm.get(enc) or {}
        for field, fmt in (
            ("intact_lag1_mean", "{:.5f}"),
            ("reencoded_perm_lag1_mean", "{:.5f}"),
            ("intact_cloud_cosine_mean", "{:.5f}"),
            ("reencoded_perm_cloud_cosine_mean", "{:.5f}"),
            ("intact_eff_rank_mean", "{:.4f}"),
            ("reencoded_perm_eff_rank_mean", "{:.4f}"),
        ):
            val = ce.get(field)
            if val is not None and fmt.format(float(val)) not in paper:
                report.fail(f"paper/redraft_geometry.md missing re-encoded contextual {enc}.{field} ({fmt.format(float(val))})")

    prim_b1_eff = [float(null_z[e]["cloud_spherical_gaussian_z_intact"]["centered_effective_rank"]["mean"]) for e in H3_PRIMARY_ENCODERS]
    prim_b2_int = [float(null_z[e]["trajectory_permutation_z_intact"]["lag1_cosine_mean"]["mean"]) for e in H3_PRIMARY_ENCODERS]
    prim_b2_prm = [float(null_z[e]["trajectory_permutation_z_permuted"]["lag1_cosine_mean"]["mean"]) for e in H3_PRIMARY_ENCODERS]
    for lbl, val in (
        ("4-primary B1 eff-rank Z mean", sum(prim_b1_eff) / len(prim_b1_eff)),
        ("4-primary B2 intact lag1 Z mean", sum(prim_b2_int) / len(prim_b2_int)),
        ("4-primary B2 permuted lag1 Z mean", sum(prim_b2_prm) / len(prim_b2_prm)),
    ):
        tok = f"{val:.4f}"
        tok_signed = f"{val:+.4f}"
        if tok not in paper and tok_signed not in paper:
            report.fail(f"paper/redraft_geometry.md missing matched-null {lbl} ({tok_signed})")

    # 5) Verify cross-encoder CKA & RDM Pearson median and range across the 6 primary pairs in BOTH paper & README
    prim_pairs = [v for k, v in align_pairs.items() if "minilm" not in k]
    if len(prim_pairs) != 6:
        report.fail(f"Expected 6 primary cross-encoder alignment pairs in h3_trajectory_geometry.json, got {len(prim_pairs)}")
    else:
        ckas = sorted(float(v["median_cka"]) for v in prim_pairs)
        rdms = sorted(float(v["median_rdm_pearson"]) for v in prim_pairs)
        med_cka = 0.5 * (ckas[2] + ckas[3])
        med_rdm = 0.5 * (rdms[2] + rdms[3])
        for dname, dtext in (("paper/redraft_geometry.md", paper), ("README.md", readme)):
            for lbl, val in (
                ("primary CKA median", med_cka),
                ("primary CKA min", ckas[0]),
                ("primary CKA max", ckas[-1]),
                ("primary RDM median", med_rdm),
                ("primary RDM min", rdms[0]),
                ("primary RDM max", rdms[-1]),
            ):
                if f"{val:.4f}" not in dtext:
                    report.fail(f"{dname}: missing verified cross-encoder {lbl} ({val:.4f})")

    # 6) Verify RAID source_id leakage fractions in BOTH paper & README
    rand_leak_pct = f"{100.0 * float((h3c.get('random_split_summary') or {}).get('source_id_leakage_fraction', 0.0)):.2f}%"
    ood_leak_pct = f"{100.0 * float((h3c.get('ood_domain_split_summary') or {}).get('source_id_leakage_fraction', 0.0)):.2f}%"
    for dname, dtext in (("paper/redraft_geometry.md", paper), ("README.md", readme)):
        if rand_leak_pct not in dtext:
            report.fail(f"{dname}: missing verified H3c random source_id leakage ({rand_leak_pct})")
        if ood_leak_pct not in dtext:
            report.fail(f"{dname}: missing verified H3c OOD source_id leakage ({ood_leak_pct})")

    # 6b) Enforce single-generator RAID disclosure when generator OOD was not tested
    h3_ds = h3.get("dataset_summary") or {}
    raid_gens = h3_ds.get("raid_generator_models") or {}
    if h3_ds.get("generator_ood_tested") is False and len(raid_gens) == 1:
        sole_gen = next(iter(raid_gens.keys()))
        for dname, dtext in (("paper/redraft_geometry.md", paper), ("README.md", readme)):
            if sole_gen not in dtext:
                report.fail(f"{dname}: single-generator RAID deviation requires explicit disclosure of {sole_gen!r}")

    # 7) Verify H3b H2-panel partial correlations if h3b is NOT allowed pending
    if "h3b" not in allow_pending:
        pcorrs = h3b.get("partial_correlations_controlling_length_genre_5gram")
        if not isinstance(pcorrs, dict) or not pcorrs:
            report.fail(
                "h3b is not in --allow-pending, but partial_correlations_controlling_length_genre_5gram "
                "is empty or missing in h3_trajectory_geometry.json"
            )
        else:
            for enc in H3_PRIMARY_ENCODERS:
                if enc not in pcorrs or not isinstance(pcorrs.get(enc), dict) or not pcorrs[enc]:
                    report.fail(
                        f"h3_trajectory_geometry.json partial_correlations_controlling_length_genre_5gram "
                        f"missing primary encoder {enc!r}"
                    )
            all_abs_r: list[float] = []
            prose_abs_r: list[float] = []
            primary_abs_r: list[float] = []
            primary_prose_abs_r: list[float] = []
            invalid_entries = 0
            for enc_k, enc_map in pcorrs.items():
                if not isinstance(enc_map, dict):
                    continue
                for tgt_k, tgt_map in enc_map.items():
                    if not isinstance(tgt_map, dict):
                        continue
                    for feat_k, entry in tgt_map.items():
                        if not isinstance(entry, dict):
                            continue
                        r_val = _safe_float(entry.get("partial_pearson_r"))
                        n_obs = entry.get("n_obs")
                        p_holm = _safe_float(entry.get("holm_adjusted_p_value"))
                        if r_val is None or abs(r_val) > 1.0 + 1e-6:
                            report.fail(
                                f"h3_trajectory_geometry.json H3b invalid partial_pearson_r at "
                                f"{enc_k}.{tgt_k}.{feat_k}: {entry.get('partial_pearson_r')!r}"
                            )
                            invalid_entries += 1
                            continue
                        if not isinstance(n_obs, int) or n_obs <= 0:
                            report.fail(
                                f"h3_trajectory_geometry.json H3b invalid n_obs at "
                                f"{enc_k}.{tgt_k}.{feat_k}: {n_obs!r}"
                            )
                            invalid_entries += 1
                        if entry.get("holm_adjusted_p_value") is not None and (p_holm is None or not (0.0 <= p_holm <= 1.0)):
                            report.fail(
                                f"h3_trajectory_geometry.json H3b invalid holm_adjusted_p_value at "
                                f"{enc_k}.{tgt_k}.{feat_k}: {entry.get('holm_adjusted_p_value')!r}"
                            )
                            invalid_entries += 1
                        ar = abs(r_val)
                        all_abs_r.append(ar)
                        if tgt_k in ("prose_naturalness", "discourse_coherence"):
                            prose_abs_r.append(ar)
                        if enc_k in H3_PRIMARY_ENCODERS:
                            primary_abs_r.append(ar)
                            if tgt_k in ("prose_naturalness", "discourse_coherence"):
                                primary_prose_abs_r.append(ar)

            if not all_abs_r:
                report.fail(
                    "h3b is not in --allow-pending, but partial_correlations_controlling_length_genre_5gram "
                    "contains 0 finite partial_pearson_r entries"
                )
            else:
                candidate_maxima = sorted(
                    {max(pool) for pool in (all_abs_r, prose_abs_r, primary_abs_r, primary_prose_abs_r) if pool}
                )
                for dname, dtext in (("paper/redraft_geometry.md", paper), ("README.md", readme)):
                    if not any(
                        _value_in_text(dtext, mval, as_pct=False, decimals=(4, 3), signed=True)
                        for mval in candidate_maxima
                    ):
                        exp_str = ", ".join(f"{m:.4f}" for m in candidate_maxima)
                        report.fail(
                            f"{dname}: missing H3b max |partial_pearson_r| (expected one of {exp_str})"
                        )
                if invalid_entries == 0:
                    # Verify H3b H2-panel partial correlation table (Table 7b) in paper/redraft_geometry.md
                    checked_h3b_rows = 0
                    for tbl in _extract_tables(paper):
                        hdr_joined = " | ".join(h.lower() for h in tbl["headers"])
                        if "partial_correlations_controlling_length_genre_5gram" in hdr_joined:
                            for ln_no, _, cells in tbl["rows"]:
                                if len(cells) < 9:
                                    continue
                                enc = next((e for e in H3_ALL_ENCODERS if e in cells[0]), None)
                                if enc is None or enc not in pcorrs:
                                    report.fail(f"paper/redraft_geometry.md:{ln_no}: unrecognized H3b encoder row {cells[0]!r}")
                                    continue
                                ctx = f"paper/redraft_geometry.md:{ln_no} (H3b {enc})"
                                col_spec = (
                                    (1, "discourse_coherence", "mst_h0_raw"),
                                    (2, "discourse_coherence", "progression_ratio_raw"),
                                    (3, "discourse_coherence", "effective_rank_raw"),
                                    (4, "discourse_coherence", "effective_rank_z"),
                                    (5, "discourse_coherence", "lag1_cosine_z"),
                                    (6, "discourse_coherence", "turn_radians_z"),
                                    (7, "prose_naturalness", "mst_h0_raw"),
                                    (8, "prose_naturalness", "effective_rank_z"),
                                )
                                for cidx, tgt_k, feat_k in col_spec:
                                    exp_r = _safe_float(((pcorrs.get(enc) or {}).get(tgt_k) or {}).get(feat_k, {}).get("partial_pearson_r"))
                                    if exp_r is not None:
                                        _assert_close(report, f"{ctx} {tgt_k}.{feat_k}", _extract_first_float(cells[cidx]), exp_r, 0.00055)
                                checked_h3b_rows += 1
                    if checked_h3b_rows < len(H3_ALL_ENCODERS):
                        report.fail(
                            f"Expected >= {len(H3_ALL_ENCODERS)} H3b partial-correlation rows verified in "
                            f"paper/redraft_geometry.md, got {checked_h3b_rows}"
                        )
                    else:
                        report.ok(
                            f"H3b H2-panel partial correlations verified: {len(all_abs_r)} finite entries across "
                            f"{len(pcorrs)} encoders ({checked_h3b_rows} table rows, max |r|={max(all_abs_r):.4f}) matched in paper & README"
                        )

    # 8) Verify fig3 & fig4 exist on disk and are linked in BOTH paper & README
    fig_dir = results_dir / "figures"
    for stem in ("fig3_h3_trajectory_and_null_geometry", "fig4_h3_ood_collapse_and_partial_corr"):
        for ext in (".png", ".svg", ".pdf"):
            if not (fig_dir / f"{stem}{ext}").is_file():
                report.fail(f"Missing Track H3 figure on disk: results/phase2/figures/{stem}{ext}")
        png_name = f"{stem}.png"
        if png_name not in paper:
            report.fail(f"paper/redraft_geometry.md missing link to {png_name}")
        if png_name not in readme:
            report.fail(f"README.md missing link to {png_name}")

    # 9) Assert minimum row coverage across tables
    if checked_h3a_paper < len(H3_ALL_ENCODERS):
        report.fail(f"Expected >= {len(H3_ALL_ENCODERS)} H3a rows verified in paper/redraft_geometry.md, got {checked_h3a_paper}")
    if checked_h3a_readme < len(H3_ALL_ENCODERS):
        report.fail(f"Expected >= {len(H3_ALL_ENCODERS)} H3a rows verified in README.md, got {checked_h3a_readme}")
    if checked_seg_paper < len(H3_ALL_ENCODERS):
        report.fail(f"Expected >= {len(H3_ALL_ENCODERS)} H3 segmentation rows verified in paper/redraft_geometry.md, got {checked_seg_paper}")
    if checked_h3c_paper < len(ood_collapse):
        report.fail(f"Expected >= {len(ood_collapse)} H3c OOD rows verified in paper/redraft_geometry.md, got {checked_h3c_paper}")
    if checked_h3c_readme < len(H3_ALL_ENCODERS) + 1:
        report.fail(f"Expected >= {len(H3_ALL_ENCODERS) + 1} H3c rows verified in README.md, got {checked_h3c_readme}")

    report.ok(
        f"H3 manifest verification: {checked_h3a_paper}+{checked_h3a_readme} H3a rows (paper+README), "
        f"{checked_seg_paper} segmentation rows, {checked_h3c_paper}+{checked_h3c_readme} H3c OOD rows, "
        f"re-encoded contextual shifts, matched-null Z-scores, CKA/RDM alignment & fig3/fig4 links matched verbatim"
    )


def _verify_h2_tables_and_claims(
    repo_root: Path,
    docs: dict[str, str],
    report: VerifierReport,
) -> None:
    results_dir = repo_root / "results" / "phase2"
    paper = docs["paper/redraft_geometry.md"]
    readme = docs["README.md"]

    # 1) Validate W3 ledger audit receipt (`results/phase2/w3_ledger_audit_receipt.json`)
    receipt_path = results_dir / "w3_ledger_audit_receipt.json"
    if not receipt_path.is_file():
        report.fail("Track H2 is not in --allow-pending, but results/phase2/w3_ledger_audit_receipt.json is missing")
    else:
        receipt_text = receipt_path.read_text(encoding="utf-8")
        for pat_name, regex in PRIVACY_PATTERNS:
            if regex.search(receipt_text):
                report.fail(f"results/phase2/w3_ledger_audit_receipt.json: privacy/secret pattern matched ({pat_name})")
        receipt = json.loads(receipt_text)
        eb = receipt.get("extractor_balance") or {}
        merged_out = receipt.get("merged_output") or {}
        if eb.get("is_50_50_balanced") is not True:
            report.fail(f"w3_ledger_audit_receipt.json extractor_balance.is_50_50_balanced != True ({eb.get('counts')!r})")
        counts_sum = sum(int(v) for v in (eb.get("counts") or {}).values() if isinstance(v, (int, float)))
        if merged_out.get("n_families") != counts_sum or counts_sum <= 0:
            report.fail(
                f"w3_ledger_audit_receipt.json merged_output.n_families={merged_out.get('n_families')} "
                f"!= sum(extractor_balance.counts)={counts_sum}"
            )
        cf = receipt.get("cross_family_audit_linkage") or {}
        if cf.get("zero_self_family_audit_verified") is not True or cf.get("self_family_audit_violations"):
            report.fail(
                f"w3_ledger_audit_receipt.json cross-family audit check failed: "
                f"violations={cf.get('self_family_audit_violations')!r}"
            )
        leak = receipt.get("verbatim_8gram_leakage") or {}
        mean_8 = _safe_float(leak.get("mean_8gram_overlap_rate"))
        frac_8 = _safe_float(leak.get("fraction_ledgers_with_any_8gram_match"))
        if mean_8 is None and frac_8 is None:
            report.fail("w3_ledger_audit_receipt.json missing verbatim_8gram_leakage rates")
        else:
            leak_candidates = [v for v in (mean_8, frac_8) if v is not None]
            if not any(_value_in_text(paper, v, as_pct=True, decimals=(2, 3, 4)) for v in leak_candidates):
                exp = ", ".join(f"{100.0 * v:.2f}%" for v in leak_candidates)
                report.fail(f"paper/redraft_geometry.md missing W3 8-gram leakage rate ({exp})")

        gold_rec = receipt.get("gold_subset_30_omission_receipt") or {}
        gold_om = _safe_float((gold_rec.get("omission_rate_stats") or {}).get("mean"))
        gold_med = _safe_float((gold_rec.get("omission_rate_stats") or {}).get("median"))
        all_om_obj = receipt.get("omission_audit_all") or {}
        all_om = _safe_float(all_om_obj.get("mean"))
        if gold_om is None:
            report.fail("w3_ledger_audit_receipt.json missing gold_subset_30_omission_receipt.omission_rate_stats.mean")
        elif not _value_in_text(paper, gold_om, as_pct=True, decimals=(2, 3, 4)):
            report.fail(
                f"paper/redraft_geometry.md missing W3 Gold-30 extractor omission rate ({100.0 * gold_om:.2f}%)"
            )
        if gold_med is not None and not _value_in_text(paper, gold_med, as_pct=True, decimals=(2, 3, 4)):
            report.fail(
                f"paper/redraft_geometry.md missing W3 Gold-30 median omission rate ({100.0 * gold_med:.2f}%)"
            )
        if all_om is not None and not _value_in_text(paper, all_om, as_pct=True, decimals=(2, 3, 4)):
            report.fail(
                f"paper/redraft_geometry.md missing W3 overall extractor omission rate ({100.0 * all_om:.2f}%)"
            )
        n_aud = cf.get("n_audited_total")
        n_mod = all_om_obj.get("n_modality_inflation")
        n_pol = all_om_obj.get("n_polarity_or_binding_error")
        if isinstance(n_aud, int) and f"{n_aud}/{n_aud}" not in paper:
            report.fail(f"paper/redraft_geometry.md missing W3 audited count {n_aud}/{n_aud}")
        if isinstance(n_pol, int) and isinstance(n_aud, int) and f"{n_pol}/{n_aud}" not in paper:
            report.fail(f"paper/redraft_geometry.md missing W3 polarity/binding count {n_pol}/{n_aud}")
        if isinstance(n_mod, int) and isinstance(n_aud, int) and f"{n_mod}/{n_aud}" not in paper:
            report.fail(f"paper/redraft_geometry.md missing W3 modality inflation count {n_mod}/{n_aud}")

    # 2) Validate H2 factorial metrics (`results/phase2/h2_factorial_metrics.json`)
    h2_path = results_dir / "h2_factorial_metrics.json"
    if not h2_path.is_file():
        report.fail("Track H2 is not in --allow-pending, but results/phase2/h2_factorial_metrics.json is missing")
        return

    h2 = json.loads(h2_path.read_text(encoding="utf-8"))
    test80 = h2.get("held_out_test_all_80") or {}
    by_arm_80 = test80.get("by_arm") or {}
    by_arm_gold_zero = (h2.get("gold_complete_zero_omission_stratum") or {}).get("by_arm") or {}
    by_arm_gold_30 = (h2.get("gold_audit_30_stratum") or {}).get("by_arm") or {}

    missing_arms = [a for a in H2_ARMS if a not in by_arm_80]
    if missing_arms:
        report.fail(f"h2_factorial_metrics.json held_out_test_all_80.by_arm missing arms: {missing_arms}")

    # Judge reliability & sentinel catch rate
    rel_ov = (h2.get("cross_family_judge_reliability") or {}).get("overall") or {}
    if not isinstance(rel_ov.get("n_paired_items"), int) or rel_ov["n_paired_items"] <= 0:
        report.fail(f"h2_factorial_metrics.json invalid cross_family_judge_reliability.overall.n_paired_items={rel_ov.get('n_paired_items')!r}")
    sent_val = h2.get("sentinel_validation") or {}
    sent_rate = _safe_float(sent_val.get("overall_catch_rate"))
    if sent_rate is None or not (0.0 <= sent_rate <= 1.0):
        report.fail(f"h2_factorial_metrics.json invalid sentinel_validation.overall_catch_rate={sent_rate!r}")
    elif not _value_in_text(paper, sent_rate, as_pct=True, decimals=(2, 1, 4)):
        report.fail(f"paper/redraft_geometry.md missing H2 sentinel catch rate ({100.0 * sent_rate:.2f}%)")
    for jname, jmeta in sorted((sent_val.get("by_judge") or {}).items()):
        jrate = _safe_float((jmeta or {}).get("catch_rate"))
        if jrate is not None and not _value_in_text(paper, jrate, as_pct=True, decimals=(2, 1, 4)):
            report.fail(f"paper/redraft_geometry.md missing H2 sentinel catch rate for {jname} ({100.0 * jrate:.2f}%)")

    # A5 distractor intrusion rate in paper & README
    a5 = (h2.get("a5_distractor_intrusion") or {}).get("overall_test") or {}
    a5_rate = _safe_float(a5.get("intrusion_rate"))
    if a5_rate is None or not (0.0 <= a5_rate <= 1.0):
        report.fail(f"h2_factorial_metrics.json missing/invalid a5_distractor_intrusion.overall_test.intrusion_rate={a5_rate!r}")
    else:
        for dname, dtext in (("paper/redraft_geometry.md", paper), ("README.md", readme)):
            if not _value_in_text(dtext, a5_rate, as_pct=True, decimals=(2, 1, 4)):
                report.fail(f"{dname}: missing H2 A5 intrusion_rate ({100.0 * a5_rate:.2f}%) from h2_factorial_metrics.json")

    # Parse H2 6-arm table in paper/redraft_geometry.md
    checked_arm_rows = 0
    for tbl in _extract_tables(paper):
        hdr_joined = " | ".join(h.lower() for h in tbl["headers"])
        if "unique 5-gram overlap" in hdr_joined and "templated narration" in hdr_joined:
            for ln_no, _, cells in tbl["rows"]:
                if len(cells) < 10:
                    continue
                arm_key = next((a for a in H2_ARMS if a in cells[0]), None)
                if arm_key is None:
                    m_short = re.search(r"\b(A[0-5])\b", cells[0])
                    if m_short:
                        arm_key = H2_ARM_SHORT_MAP[m_short.group(1)]
                if arm_key is None or arm_key not in by_arm_80:
                    report.fail(f"paper/redraft_geometry.md:{ln_no}: unrecognized H2 arm row {cells[0]!r}")
                    continue
                ad = by_arm_80[arm_key]
                ctx = f"paper/redraft_geometry.md:{ln_no} (H2 {arm_key})"

                # Col 3: Unique 5-Gram Overlap (All 80 Test) — allow fraction or %
                ov80 = _safe_float((ad.get("overlap_5gram") or {}).get("mean"))
                if ov80 is not None:
                    _assert_close_any(
                        report,
                        f"{ctx} overlap_5gram (All 80)",
                        _extract_first_float(cells[3]),
                        [(100.0 * ov80, 0.055), (ov80, 0.00055)],
                    )

                # Col 4: Unique 5-Gram Overlap (Gold-30 / Gold-Complete)
                gold_cands: list[tuple[float, float]] = []
                for g_map in (by_arm_gold_zero, by_arm_gold_30):
                    gv = _safe_float(((g_map.get(arm_key) or {}).get("overlap_5gram") or {}).get("mean"))
                    if gv is not None:
                        gold_cands.extend([(100.0 * gv, 0.055), (gv, 0.00055)])
                if gold_cands:
                    _assert_close_any(report, f"{ctx} overlap_5gram (Gold-30)", _extract_first_float(cells[4]), gold_cands)

                # Col 5: Alt-Order Kendall's tau
                tau = _safe_float((ad.get("kendall_tau_alternative") or {}).get("mean"))
                if tau is not None:
                    _assert_close(report, f"{ctx} kendall_tau_alternative", _extract_first_float(cells[5]), tau, 0.0055)

                # Col 6: Critical Error Rate (All 80 Test)
                crit_cands: list[tuple[float, float]] = []
                jqy = ad.get("joint_qualified_yield") or {}
                em_err = _safe_float(jqy.get("emitted_critical_error_rate"))
                if em_err is not None:
                    crit_cands.extend([(100.0 * em_err, 0.055), (em_err, 0.00055)])
                fid_r = _safe_float(jqy.get("all_attempt_fidelity_rate"))
                if fid_r is not None:
                    err_all = max(0.0, 1.0 - fid_r)
                    crit_cands.extend([(100.0 * err_all, 0.055), (err_all, 0.00055)])
                sup_m = _safe_float((ad.get("blind_output_support") or {}).get("mean"))
                if sup_m is not None:
                    sup_err = max(0.0, 1.0 - sup_m)
                    crit_cands.extend([(100.0 * sup_err, 0.055), (sup_err, 0.00055)])
                if crit_cands:
                    _assert_close_any(report, f"{ctx} critical error rate", _extract_first_float(cells[6]), crit_cands)

                # Col 7: Certainty Inflation Rate (deterministic cue and/or 1 - blind_modality_preservation)
                cert_cands: list[tuple[float, float]] = []
                c_cue = _safe_float((ad.get("certainty_inflation_cue_rate") or {}).get("mean"))
                if c_cue is not None:
                    cert_cands.extend([(100.0 * c_cue, 0.055), (c_cue, 0.00055)])
                mod_m = _safe_float((ad.get("blind_modality_preservation") or {}).get("mean"))
                if mod_m is not None:
                    mod_inf = max(0.0, 1.0 - mod_m)
                    cert_cands.extend([(100.0 * mod_inf, 0.055), (mod_inf, 0.00055)])
                c7_nums = _extract_all_floats(cells[7])
                if len(c7_nums) >= 2 and c_cue is not None and mod_m is not None:
                    _assert_close_any(report, f"{ctx} certainty cue", c7_nums[0], [(100.0 * c_cue, 0.055), (c_cue, 0.00055)])
                    _assert_close_any(report, f"{ctx} blind modality fail", c7_nums[1], [(100.0 * (1.0 - mod_m), 0.055), (1.0 - mod_m, 0.00055)])
                elif cert_cands:
                    _assert_close_any(report, f"{ctx} certainty inflation rate", _extract_first_float(cells[7]), cert_cands)

                # Col 8: Blind Naturalness (1-5)
                nat = _safe_float((ad.get("blind_prose_naturalness") or {}).get("mean"))
                if nat is not None:
                    _assert_close(report, f"{ctx} blind_prose_naturalness", _extract_first_float(cells[8]), nat, 0.015)

                # Col 9: Templated Narration (%)
                tpl = _safe_float((ad.get("blind_templated_slot_narration") or {}).get("mean"))
                if tpl is not None:
                    _assert_close_any(
                        report,
                        f"{ctx} templated narration",
                        _extract_first_float(cells[9]),
                        [(100.0 * tpl, 0.055), (tpl, 0.00055)],
                    )
                checked_arm_rows += 1

    if checked_arm_rows < len(H2_ARMS):
        report.fail(f"Expected >= {len(H2_ARMS)} H2 arm rows verified in paper/redraft_geometry.md, got {checked_arm_rows}")

    # Confirmatory H2 paired contrasts in paper & README
    contrasts = test80.get("paired_contrasts_holm") or {}
    ov_a4_a0 = ((contrasts.get("overlap_5gram") or {}).get("A4_minus_A0_pipeline_vs_baseline") or {})
    ov_diff = _safe_float(ov_a4_a0.get("mean_difference"))
    if ov_diff is None:
        report.fail("h2_factorial_metrics.json missing paired_contrasts_holm.overlap_5gram.A4_minus_A0_pipeline_vs_baseline")
    else:
        for dname, dtext in (("paper/redraft_geometry.md", paper), ("README.md", readme)):
            if not _value_in_text(dtext, ov_diff, as_pct=True, decimals=(2, 1, 4), signed=True):
                report.fail(f"{dname}: missing H2 A4 - A0 5-gram overlap delta ({100.0 * ov_diff:+.2f} pp)")

    h2_paper_contrasts = (
        ("overlap_5gram", "A3_minus_A1_obscure_orig", True, (2, 1)),
        ("overlap_5gram", "A4_minus_A2_obscure_alt", True, (2, 1)),
        ("overlap_5gram", "A5_minus_A4_length_distractor_control", True, (2, 1)),
        ("kendall_tau_alternative", "A4_minus_A0_pipeline_vs_baseline", False, (4, 3)),
        ("kendall_tau_alternative", "A4_minus_A2_obscure_alt", False, (4, 3)),
        ("redraft_verify_v2_wf_pass", "A4_minus_A0_pipeline_vs_baseline", True, (2, 1)),
        ("blind_output_support", "A4_minus_A0_pipeline_vs_baseline", True, (2, 1)),
        ("blind_prose_naturalness", "A4_minus_A0_pipeline_vs_baseline", False, (2, 4)),
    )
    for m_key, c_key, as_pct, decs in h2_paper_contrasts:
        val = _safe_float(((contrasts.get(m_key) or {}).get(c_key) or {}).get("mean_difference"))
        if val is None:
            report.fail(f"h2_factorial_metrics.json missing paired_contrasts_holm.{m_key}.{c_key}")
        elif not _value_in_text(paper, val, as_pct=as_pct, decimals=decs, signed=True):
            fmt = f"{100.0 * val:+.2f} pp" if as_pct else f"{val:+.4f}"
            report.fail(f"paper/redraft_geometry.md missing H2 contrast {m_key}.{c_key} ({fmt})")

    # Figure 2 presence & links
    fig_dir = results_dir / "figures"
    fig2_stem = "fig2_h2_source_obscured_factorial"
    for ext in (".png", ".svg", ".pdf"):
        if not (fig_dir / f"{fig2_stem}{ext}").is_file():
            report.fail(f"Missing Track H2 figure on disk: results/phase2/figures/{fig2_stem}{ext}")
    for dname, dtext in (("paper/redraft_geometry.md", paper), ("README.md", readme)):
        if f"{fig2_stem}.png" not in dtext:
            report.fail(f"{dname}: missing link to {fig2_stem}.png")

    report.ok(
        f"Track H2 manifest & W3 receipt verified: {checked_arm_rows} arm rows, A5 intrusion, "
        f"sentinel/reliability checks, A4-A0 contrast & fig2 links"
    )


def _verify_h4_tables_and_claims(
    repo_root: Path,
    docs: dict[str, str],
    report: VerifierReport,
) -> None:
    results_dir = repo_root / "results" / "phase2"
    paper = docs["paper/redraft_geometry.md"]
    readme = docs["README.md"]

    h4_path = results_dir / "h4_selection_ablation.json"
    if not h4_path.is_file():
        report.fail("Track H4 is not in --allow-pending, but results/phase2/h4_selection_ablation.json is missing")
        return

    h4 = json.loads(h4_path.read_text(encoding="utf-8"))
    policies = h4.get("policies")
    if not isinstance(policies, dict) or not policies:
        report.fail("h4_selection_ablation.json missing non-empty 'policies' object")
        return

    ds = h4.get("dataset_summary") or {}
    expected_policies = list(H4_ALL_POLICIES if ds.get("s3_included") else H4_CORE_POLICIES)
    for pol in expected_policies:
        if pol not in policies:
            report.fail(f"h4_selection_ablation.json missing required policy {pol!r}")

    rel_ov = (h4.get("cross_family_judge_reliability") or {}).get("overall") or {}
    if not isinstance(rel_ov.get("n_paired_items"), int) or rel_ov["n_paired_items"] <= 0:
        report.fail(f"h4_selection_ablation.json invalid cross_family_judge_reliability.overall.n_paired_items={rel_ov.get('n_paired_items')!r}")
    sent_rate = _safe_float((h4.get("sentinel_validation") or {}).get("overall_catch_rate"))
    if sent_rate is None or not (0.0 <= sent_rate <= 1.0):
        report.fail(f"h4_selection_ablation.json invalid sentinel_validation.overall_catch_rate={sent_rate!r}")

    # Parse Track H4 policy table in paper/redraft_geometry.md
    checked_h4_rows = 0
    for tbl in _extract_tables(paper):
        hdr_joined = " | ".join(h.lower() for h in tbl["headers"])
        if "joint qualified yield" in hdr_joined and "safe abstention" in hdr_joined and "critical error" in hdr_joined:
            for ln_no, _, cells in tbl["rows"]:
                if len(cells) < 8:
                    continue
                pol = next((p for p in H4_ALL_POLICIES if p in cells[0]), None)
                if pol is None:
                    report.fail(f"paper/redraft_geometry.md:{ln_no}: unrecognized H4 policy row {cells[0]!r}")
                    continue
                if pol not in policies:
                    continue
                pdata = policies[pol]
                ctx = f"paper/redraft_geometry.md:{ln_no} (H4 {pol})"

                jqy = _safe_float(pdata.get("joint_qualified_yield"))
                if jqy is not None:
                    _assert_close_any(
                        report,
                        f"{ctx} JQY",
                        _extract_first_float(cells[3]),
                        [(100.0 * jqy, 0.055), (jqy, 0.00055)],
                    )
                abst = _safe_float(pdata.get("safe_abstention_rate"))
                if abst is not None:
                    _assert_close_any(
                        report,
                        f"{ctx} Safe Abstention",
                        _extract_first_float(cells[4]),
                        [(100.0 * abst, 0.055), (abst, 0.00055)],
                    )
                err_nums = _extract_all_floats(cells[5])
                ev_all = _safe_float(pdata.get("all_attempt_critical_error_rate"))
                ev_emit = _safe_float(pdata.get("emitted_critical_error_rate"))
                if len(err_nums) >= 2 and ev_all is not None and ev_emit is not None:
                    _assert_close_any(report, f"{ctx} All-Attempt Critical Error", err_nums[0], [(100.0 * ev_all, 0.055), (ev_all, 0.00055)])
                    _assert_close_any(report, f"{ctx} Emitted Critical Error", err_nums[1], [(100.0 * ev_emit, 0.055), (ev_emit, 0.00055)])
                else:
                    err_cands: list[tuple[float, float]] = []
                    for ev in (ev_all, ev_emit):
                        if ev is not None:
                            err_cands.extend([(100.0 * ev, 0.055), (ev, 0.00055)])
                    if err_cands:
                        _assert_close_any(report, f"{ctx} Critical Error", _extract_first_float(cells[5]), err_cands)

                comp = pdata.get("compute_accounting") or {}
                m_tok = _safe_float(comp.get("mean_tokens_per_attempt"))
                if m_tok is not None:
                    _assert_close(report, f"{ctx} Mean Tokens/Attempt", _extract_first_float(cells[6]), m_tok, 1.0)
                q_tok = _safe_float(comp.get("tokens_per_qualified_rewrite"))
                if q_tok is not None:
                    _assert_close(report, f"{ctx} Tokens/Qualified Rewrite", _extract_first_float(cells[7]), q_tok, 1.0)
                else:
                    # Zero qualified rewrites -> cell should indicate N/A / dash / inf (not a bogus number)
                    if _extract_first_float(cells[7]) is not None:
                        report.fail(
                            f"{ctx} Tokens/Qualified Rewrite: manifest is null (0 qualified) but table has {cells[7]!r}"
                        )
                checked_h4_rows += 1

    if checked_h4_rows < len([p for p in expected_policies if p in policies]):
        report.fail(
            f"Expected >= {len([p for p in expected_policies if p in policies])} H4 policy rows verified in "
            f"paper/redraft_geometry.md, got {checked_h4_rows}"
        )

    # Verify deconfounded paired contrasts in BOTH paper and README, plus extended H4 checks in paper
    h4_contrasts = h4.get("paired_contrasts_holm") or {}
    jqy_contrasts = h4_contrasts.get("joint_qualified_yield") or {}
    err_contrasts = h4_contrasts.get("all_attempt_critical_error") or {}
    for cname, label in (
        ("S1b_minus_S1_verifier_gate_isolation", "S1b - S1 JQY"),
        ("S2_minus_S1b_obscured_drafting_isolation", "S2 - S1b JQY"),
    ):
        cd = jqy_contrasts.get(cname) or {}
        diff = _safe_float(cd.get("mean_difference"))
        if diff is None:
            report.fail(f"h4_selection_ablation.json missing paired_contrasts_holm.joint_qualified_yield.{cname}")
        else:
            for dname, dtext in (("paper/redraft_geometry.md", paper), ("README.md", readme)):
                if not _value_in_text(dtext, diff, as_pct=True, decimals=(2, 1, 4), signed=True):
                    report.fail(f"{dname}: missing H4 {label} delta ({100.0 * diff:+.2f} pp)")

    for cmap, cname, label in (
        (jqy_contrasts, "S2_minus_S1_full_vs_cosine_bo3", "S2 - S1 JQY"),
        (err_contrasts, "S2_minus_S0_full_vs_greedy", "S2 - S0 all-attempt error"),
        (err_contrasts, "S2_minus_S1_full_vs_cosine_bo3", "S2 - S1 all-attempt error"),
    ):
        diff = _safe_float((cmap.get(cname) or {}).get("mean_difference"))
        if diff is not None and not _value_in_text(paper, diff, as_pct=True, decimals=(2, 1, 4), signed=True):
            report.fail(f"paper/redraft_geometry.md missing H4 {label} delta ({100.0 * diff:+.2f} pp)")

    if sent_rate is not None and not _value_in_text(paper, sent_rate, as_pct=True, decimals=(2, 1, 4)):
        report.fail(f"paper/redraft_geometry.md missing H4 sentinel catch rate ({100.0 * sent_rate:.2f}%)")
    s1b_nat = _safe_float((policies.get("S1b_A0_verify_bo3") or {}).get("emitted_mean_naturalness"))
    if s1b_nat is not None and not _value_in_text(paper, s1b_nat, as_pct=False, decimals=(2, 4)):
        report.fail(f"paper/redraft_geometry.md missing H4 S1b emitted naturalness ({s1b_nat:.2f})")

    # Verify Figure 5 exists on disk (.png/.svg/.pdf) and is linked in paper & README
    fig_dir = results_dir / "figures"
    fig5_canonical = "fig5_h4_selection_frontier_and_abstention"
    fig5_legacy = "fig5_h4_selection_yield_pareto"
    fig5_stem = fig5_canonical if (fig_dir / f"{fig5_canonical}.png").is_file() else (
        fig5_legacy if (fig_dir / f"{fig5_legacy}.png").is_file() else fig5_canonical
    )
    for ext in (".png", ".svg", ".pdf"):
        if not (fig_dir / f"{fig5_stem}{ext}").is_file():
            report.fail(f"Missing Track H4 figure on disk: results/phase2/figures/{fig5_stem}{ext}")
    for dname, dtext in (("paper/redraft_geometry.md", paper), ("README.md", readme)):
        if f"{fig5_stem}.png" not in dtext:
            report.fail(f"{dname}: missing link to {fig5_stem}.png")

    report.ok(
        f"Track H4 manifest verified: {checked_h4_rows} policy rows, S1b-S1 & S2-S1b contrasts, "
        f"sentinel/reliability checks & {fig5_stem} links"
    )


def _verify_optional_track_manifests(
    repo_root: Path,
    docs: dict[str, str],
    allow_pending: set[str],
    report: VerifierReport,
) -> None:
    # Track H2
    if "h2" not in allow_pending:
        _verify_h2_tables_and_claims(repo_root, docs, report)

    # Track H3 (W6_raid; H3b H2-panel gated separately by 'h3b')
    if "h3" not in allow_pending:
        _verify_h3_tables_and_claims(repo_root, docs, allow_pending, report)

    # Track H4
    if "h4" not in allow_pending:
        _verify_h4_tables_and_claims(repo_root, docs, report)


# ---------------------------------------------------------------------------
# 4. GFM Table, LaTeX Hygiene, GitHub MathJax P0 Gates & Local Link Integrity
# ---------------------------------------------------------------------------

def _match_fence_open(line: str) -> tuple[str, int, str] | None:
    """Return (fence_char, fence_len, lang) if `line` opens a Markdown code fence."""
    m = re.match(r"^\s*(`{3,}|~{3,})(.*)$", line)
    if not m:
        return None
    fence = m.group(1)
    info = m.group(2).strip()
    # Backtick info strings cannot contain backticks per CommonMark.
    if fence[0] == "`" and "`" in info:
        return None
    lang = info.split()[0].lower() if info else ""
    return fence[0], len(fence), lang


def _is_fence_close(line: str, fence_char: str, fence_len: int) -> bool:
    """Return True if `line` closes a Markdown code fence of `(fence_char, fence_len)`."""
    m = re.match(rf"^\s*({re.escape(fence_char)}{{{fence_len},}})\s*$", line)
    return m is not None


def check_github_mathjax_p0_gates(
    mathjax_docs: dict[str, str],
    report: VerifierReport,
) -> dict[str, dict[str, int]]:
    """Enforce GitHub Chromium MathJax P0 gates across all required Markdown docs.

    Hard errors:
      - Any unescaped `$$` display math delimiter (use fenced ```` ```math ```` blocks instead).
      - Any `\\operatorname` macro anywhere outside non-math code blocks/inline code (use `\\mathrm{...}`).
      - Inline + fenced math block count > 600 in any single file.
      - Unclosed fenced ```` ```math ```` block or bare unescaped `%` inside a fenced ```` ```math ```` block.

    Warnings:
      - Inline + fenced math block count > 550 (and <= 600) in any single file.
    """
    summary: dict[str, dict[str, int]] = {}
    errors_before = len(report.errors)

    dd_re = re.compile(r"(?<!\\)\$\$")
    op_re = re.compile(r"\\operatorname\b")
    bare_pct_re = re.compile(r"(?<!\\)%")
    inline_dd_re = re.compile(r"(?<!\\)\$\$.*?(?<!\\)\$\$")
    single_dollar_re = re.compile(r"(?<!\\)\$")

    for rel_name, text in mathjax_docs.items():
        inline_math = 0
        fenced_math = 0
        indented_math_fences = 0
        dd_hits = 0
        operatorname_hits = 0

        in_fence = False
        fence_char = ""
        fence_len = 0
        in_math_fence = False
        math_fence_start = 0

        for ln_no, line in enumerate(text.splitlines(), start=1):
            if not in_fence:
                opened = _match_fence_open(line)
                if opened is not None:
                    fence_char, fence_len, lang = opened
                    in_fence = True
                    if lang == "math":
                        in_math_fence = True
                        math_fence_start = ln_no
                        fenced_math += 1
                        if line != line.lstrip():
                            indented_math_fences += 1
                            report.fail(
                                f"{rel_name}:{ln_no}: indented fenced ```math block is forbidden "
                                f"(GitHub GFM breaks display math inside list items; place ```math at column 0)"
                            )
                    else:
                        in_math_fence = False
                    continue

                stripped_code = _strip_inline_code(line)
                dd_matches = list(dd_re.finditer(stripped_code))
                if dd_matches:
                    dd_hits += len(dd_matches)
                    report.fail(
                        f"{rel_name}:{ln_no}: forbidden '$$' display math delimiter "
                        f"(P0 gate: use fenced ```math ... ``` blocks instead)"
                    )

                op_matches = list(op_re.finditer(stripped_code))
                if op_matches:
                    operatorname_hits += len(op_matches)
                    report.fail(
                        f"{rel_name}:{ln_no}: forbidden '\\operatorname' macro "
                        f"(P0 gate: use '\\mathrm{{...}}' instead)"
                    )

                no_dd = inline_dd_re.sub("", stripped_code)
                dollars = list(single_dollar_re.finditer(no_dd))
                if len(dollars) % 2 == 0:
                    inline_math += len(dollars) // 2
            else:
                if _is_fence_close(line, fence_char, fence_len):
                    in_fence = False
                    in_math_fence = False
                    fence_char = ""
                    fence_len = 0
                    continue
                if in_math_fence:
                    dd_in_fence = list(dd_re.finditer(line))
                    if dd_in_fence:
                        dd_hits += len(dd_in_fence)
                        report.fail(
                            f"{rel_name}:{ln_no}: forbidden '$$' delimiter inside fenced ```math block"
                        )
                    op_in_fence = list(op_re.finditer(line))
                    if op_in_fence:
                        operatorname_hits += len(op_in_fence)
                        report.fail(
                            f"{rel_name}:{ln_no}: forbidden '\\operatorname' inside fenced ```math block "
                            f"(P0 gate: use '\\mathrm{{...}}' instead)"
                        )
                    if bare_pct_re.search(line):
                        report.fail(
                            f"{rel_name}:{ln_no}: bare unescaped '%' inside fenced ```math block"
                        )

        if in_math_fence:
            report.fail(f"{rel_name}:{math_fence_start}: unclosed fenced ```math block")

        total_math = inline_math + fenced_math
        if total_math > MATHJAX_MAX_BLOCKS_HARD:
            report.fail(
                f"{rel_name}: {total_math} math blocks ({inline_math} inline + {fenced_math} fenced) "
                f"exceeds GitHub Chromium MathJax P0 hard limit ({MATHJAX_MAX_BLOCKS_HARD})"
            )
        elif total_math > MATHJAX_MAX_BLOCKS_WARN:
            report.warn(
                f"{rel_name}: {total_math} math blocks ({inline_math} inline + {fenced_math} fenced) "
                f"exceeds target ceiling ({MATHJAX_MAX_BLOCKS_WARN}; hard limit {MATHJAX_MAX_BLOCKS_HARD})"
            )

        summary[rel_name] = {
            "inline_math": inline_math,
            "fenced_math": fenced_math,
            "indented_math_fences": indented_math_fences,
            "total_math": total_math,
            "dd_delimiters": dd_hits,
            "operatorname": operatorname_hits,
        }

    if len(report.errors) == errors_before:
        breakdown = ", ".join(
            f"{k}={v['total_math']} ({v['inline_math']}i+{v['fenced_math']}f)"
            for k, v in summary.items()
        )
        report.ok(
            f"GitHub MathJax P0 gates ({len(mathjax_docs)} files): 0 '$$', 0 '\\operatorname', "
            f"all <={MATHJAX_MAX_BLOCKS_HARD} math blocks [{breakdown}]"
        )
    return summary


def check_gfm_latex_and_links(
    repo_root: Path,
    docs: dict[str, str],
    allow_pending: set[str],
    report: VerifierReport,
) -> None:
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
    ref_re = re.compile(r"^\s*\[[^\]]+\]:\s*(\S+)\s*$")

    total_tables = 0
    total_links = 0

    for rel_name, text in docs.items():
        doc_path = repo_root / rel_name
        non_code = _strip_fenced_code(text)

        # 4a) Inline math $...$ balance & bare % check
        for ln_no, line in non_code:
            stripped_code = _strip_inline_code(line)
            no_dd = re.sub(r"(?<!\\)\$\$.*?(?<!\\)\$\$", "", stripped_code)
            dollars = [m.start() for m in re.finditer(r"(?<!\\)\$", no_dd)]
            if len(dollars) % 2 != 0:
                report.fail(f"{rel_name}:{ln_no}: unbalanced inline '$' math delimiter")
            else:
                for k in range(0, len(dollars), 2):
                    seg = no_dd[dollars[k] + 1:dollars[k + 1]]
                    if re.search(r"(?<!\\)%", seg):
                        report.fail(f"{rel_name}:{ln_no}: bare unescaped '%' inside inline math ${seg}$")

        # 4b) GFM tables: consistent column count + zero unescaped | in math/code spans
        tables = _extract_tables(text)
        total_tables += len(tables)
        for tbl in tables:
            ncols = len(tbl["headers"])
            if tbl["sep_cols"] != ncols:
                report.fail(
                    f"{rel_name}:{tbl['header_line']}: table header has {ncols} cols "
                    f"but separator has {tbl['sep_cols']} cols"
                )
            for ln_no, raw_line, cells in tbl["rows"]:
                if len(cells) != ncols:
                    report.fail(
                        f"{rel_name}:{ln_no}: table row has {len(cells)} cols, expected {ncols}"
                    )
                # Check raw_line for unescaped | inside `...` or $...$
                for span in re.finditer(r"`[^`]*`", raw_line):
                    if re.search(r"(?<!\\)\|", span.group(0)):
                        report.fail(f"{rel_name}:{ln_no}: unescaped '|' inside inline code span in table: {span.group(0)!r}")
                no_code = _strip_inline_code(raw_line)
                for span in re.finditer(r"(?<!\\)\$([^$]+)(?<!\\)\$", no_code):
                    if re.search(r"(?<!\\)\|", span.group(1)):
                        report.fail(f"{rel_name}:{ln_no}: unescaped '|' inside inline math in table: ${span.group(1)}$")

        # 4d) Local markdown link integrity
        for ln_no, line in non_code:
            clean_line = _strip_inline_code(line)
            targets: list[str] = [m.group(1) for m in link_re.finditer(clean_line)]
            rm = ref_re.match(clean_line)
            if rm:
                targets.append(rm.group(1))
            for raw_target in targets:
                target = raw_target.strip("<>")
                if target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                target_path_str = target.split("#", 1)[0].split("?", 1)[0]
                if not target_path_str:
                    continue
                total_links += 1
                resolved = (doc_path.parent / target_path_str).resolve()
                if resolved.exists():
                    continue
                # Allow pending Phase 2 figures ONLY when their track is in allow_pending
                fig_track = FIGURE_TRACK_MAP.get(resolved.name)
                is_phase2_fig = (
                    fig_track is not None
                    and resolved.parent == (repo_root / "results" / "phase2" / "figures").resolve()
                )
                if is_phase2_fig and fig_track in allow_pending:
                    report.pending_figures.append(f"{rel_name}:{ln_no} -> {target_path_str} ({fig_track})")
                else:
                    report.fail(f"{rel_name}:{ln_no}: broken local link {target!r} (resolved {resolved.name})")

    report.ok(
        f"GFM/LaTeX/link hygiene: {total_tables} tables and {total_links} local links checked "
        f"({len(report.pending_figures)} allowed pending figure links)"
    )


# ---------------------------------------------------------------------------
# 5. Privacy & Secret Scan
# ---------------------------------------------------------------------------

def check_privacy_and_secrets(repo_root: Path, scan_paths: list[str], report: VerifierReport) -> None:
    hits = 0
    for rel_name in scan_paths:
        p = repo_root / rel_name
        if not p.is_file():
            continue
        for ln_no, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
            for pat_name, regex in PRIVACY_PATTERNS:
                if regex.search(line):
                    report.fail(f"{rel_name}:{ln_no}: privacy/secret pattern matched ({pat_name})")
                    hits += 1
    if hits == 0:
        report.ok(f"Privacy & secret scan: 0 hits across {len(scan_paths)} files")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_allow_pending(raw: str) -> set[str]:
    if not raw.strip():
        return set()
    tracks = {t.strip().lower() for t in raw.split(",") if t.strip()}
    unknown = sorted(tracks - VALID_PENDING_TRACKS)
    if unknown:
        raise ValueError(
            f"Unknown --allow-pending track(s): {unknown}. Valid values: {sorted(VALID_PENDING_TRACKS)}"
        )
    return tracks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify Phase 2 manuscript/README numbers, SHA-256 manifest, GFM/LaTeX hygiene, and privacy."
    )
    parser.add_argument(
        "--allow-pending",
        default="",
        help=(
            "Comma-separated list of unfinished tracks allowed to retain [[PENDING_*]] tokens "
            "(e.g., h2,h3b,h4). Default empty = strict release mode (0 pending allowed)."
        ),
    )
    parser.add_argument(
        "--repo-root",
        default=str(Path(__file__).resolve().parents[2]),
        help="Repository root directory.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON report to stdout.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        allow_pending = parse_allow_pending(args.allow_pending)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    repo_root = Path(args.repo_root).resolve()
    report = VerifierReport()

    doc_files = [
        "paper/redraft_geometry.md",
        "README.md",
        "JOURNAL.md",
    ]
    docs: dict[str, str] = {}
    for rel in doc_files:
        p = repo_root / rel
        if not p.is_file():
            report.fail(f"Required document missing: {rel}")
        else:
            docs[rel] = p.read_text(encoding="utf-8")

    mathjax_docs: dict[str, str] = {}
    for rel in MATHJAX_P0_FILES:
        if rel in docs:
            mathjax_docs[rel] = docs[rel]
        else:
            p = repo_root / rel
            if not p.is_file():
                report.fail(f"Required MathJax P0 gate document missing: {rel}")
            else:
                mathjax_docs[rel] = p.read_text(encoding="utf-8")

    mathjax_summary: dict[str, dict[str, int]] = {}
    if "paper/redraft_geometry.md" in docs and "README.md" in docs:
        check_pending_tokens(docs, allow_pending, report)
        manifest = check_manifest_sha256(repo_root, allow_pending, report)
        _verify_w0_w1_and_digests(repo_root, docs["paper/redraft_geometry.md"], manifest, report)
        _verify_h1_tables_and_claims(repo_root, docs, allow_pending, report)
        _verify_optional_track_manifests(repo_root, docs, allow_pending, report)
        gfm_docs = dict(docs)
        for rel, text in mathjax_docs.items():
            gfm_docs.setdefault(rel, text)
        check_gfm_latex_and_links(repo_root, gfm_docs, allow_pending, report)
        mathjax_summary = check_github_mathjax_p0_gates(mathjax_docs, report)

    privacy_files = list(dict.fromkeys([*doc_files, *MATHJAX_P0_FILES, "experiments/phase2/verify_paper_numbers.py"]))
    check_privacy_and_secrets(
        repo_root,
        privacy_files,
        report,
    )

    payload = {
        "ok": len(report.errors) == 0,
        "allow_pending": sorted(allow_pending),
        "checks_passed": report.checks_passed,
        "pending_token_counts": dict(sorted(report.pending_counts.items())),
        "pending_figures_count": len(report.pending_figures),
        "mathjax_p0_counts": mathjax_summary,
        "warnings": report.warnings,
        "errors": report.errors,
    }

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        mode = f"allow-pending={','.join(sorted(allow_pending))}" if allow_pending else "STRICT (0 pending allowed)"
        print(f"[verify_paper_numbers] Mode: {mode}")
        for msg in report.checks_passed:
            print(f"  PASS: {msg}")
        for msg in report.warnings:
            print(f"  WARN: {msg}")
        for msg in report.errors:
            print(f"  FAIL: {msg}")
        status = "PASSED" if payload["ok"] else f"FAILED ({len(report.errors)} error(s))"
        print(f"[verify_paper_numbers] Result: {status}")

    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
