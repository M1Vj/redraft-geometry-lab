#!/usr/bin/env python3
"""Phase 2 Pure-NumPy Statistical Engine & Publication Figure Generator.

Reads completed working outputs under `results/phase2/work/` (gracefully supporting partial
or full track subsets via `--tracks h1,h2,h3,h4`) and emits:
  - `results/phase2/h1_verifier_blindspots.json`
  - `results/phase2/h2_factorial_metrics.json`
  - `results/phase2/h3_trajectory_geometry.json`
  - `results/phase2/h4_selection_ablation.json`
  - `results/phase2/manifest_sha256.json`
  - `results/phase2/figures/` (5 publication-grade Okabe-Ito figures in 300-DPI PNG + vector SVG + vector PDF)

Zero sklearn/scipy required: L2-regularized logistic (Newton-IRLS), Ridge regression,
partial correlation with family-cluster bootstrap, exact rank-based AUROC cluster bootstrap,
and Holm-Bonferroni FWER are implemented in pure NumPy + `redraft_geometry_lab.evaluation`.
Matplotlib is strictly isolated inside `generate_figures()` so statistical analysis runs
cleanly without matplotlib, and figures render cleanly via `uv run --with matplotlib`.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "src"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path and Path(_p).exists():
        sys.path.insert(0, _p)

from config import CROSS_FAMILY_JUDGES, SEED
from redraft_geometry_lab.ablation import PHASE2_ARMS
from redraft_geometry_lab.evaluation import (
    _auroc,
    gwet_ac1,
    holm_bonferroni,
    joint_qualified_yield,
    krippendorff_alpha_interval,
    paired_family_bootstrap_pvalue,
    per_class_fnr_at_fpr,
)

H1_CONTROLLED_CLASSES = (
    "negation_flip",
    "quantity_swap",
    "unit_corruption",
    "number_entity_binding_swap",
    "entity_role_reversal",
    "certainty_inflation",
    "causal_flip",
    "required_claim_omission",
)

H1_COSINE_KEYS = (
    "cosine_minilm",
    "cosine_e5_large",
    "cosine_bge_m3",
    "cosine_modernbert_embed",
    "cosine_qwen3_embed_06b",
    "cosine_qwen3_embed_4b",
)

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

H3_B0_KEYS = ("n_words", "n_sentences", "mean_sent_len", "std_sent_len", "punct_rate", "ttr")
H3_CLOUD_METRICS = ("pairwise_cosine_mean", "centered_effective_rank", "centered_stable_rank", "mst_h0_cosine_length")
H3_TRAJ_METRICS = ("lag1_cosine_mean", "lag2_cosine_mean", "chord_step_mean", "turn_radians_mean", "progression_ratio", "recurrence_rate")


# ---------------------------------------------------------------------------
# I/O Helpers
# ---------------------------------------------------------------------------

def _resolve_jsonl(path: Path) -> Path | None:
    if path.is_file():
        return path
    gz = Path(str(path) + ".gz")
    if gz.is_file():
        return gz
    return None


def _strip_jsonl_suffix(path: Path) -> str:
    name = path.name
    if name.endswith(".jsonl.gz"):
        return name[:-len(".jsonl.gz")]
    if name.endswith(".jsonl"):
        return name[:-len(".jsonl")]
    return path.stem


def _glob_jsonl(directory: Path, pattern: str) -> list[Path]:
    """Glob `.jsonl` and `.jsonl.gz` shards, avoiding duplicate reads if both exist for the same stem."""
    if not directory.is_dir():
        return []
    by_stem: dict[str, Path] = {}
    # Register .jsonl.gz first, then allow uncompressed .jsonl to take precedence if both exist
    for p in sorted(directory.glob(pattern + ".gz")):
        if p.is_file():
            by_stem[_strip_jsonl_suffix(p)] = p
    for p in sorted(directory.glob(pattern)):
        if p.is_file():
            by_stem[_strip_jsonl_suffix(p)] = p
    return [by_stem[k] for k in sorted(by_stem.keys())]


def _read_jsonl(path: Path) -> list[dict]:
    import gzip
    target = _resolve_jsonl(path)
    if target is None:
        raise FileNotFoundError(f"JSONL file not found: {path}")
    opener = gzip.open if str(target).endswith(".gz") else open
    with opener(target, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert non-finite floats (NaN/Inf) and NumPy scalars into strict RFC-8259 JSON values."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        x = float(obj)
        return x if math.isfinite(x) else None
    return obj


def _write_json(path: Path, payload: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize_json(payload)
    text = json.dumps(clean, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        x = float(val)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _round_opt(val: float | None, ndigits: int = 6) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), ndigits)


# ---------------------------------------------------------------------------
# Pure-NumPy Statistical & ML Primitives
# ---------------------------------------------------------------------------

def _rankdata_average(a: np.ndarray) -> np.ndarray:
    """Tie-aware average ranks in [1, n] (pure NumPy)."""
    n = len(a)
    if n == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(a, kind="mergesort")
    sorted_a = a[order]
    ranks = np.empty(n, dtype=np.float64)
    # Identify boundaries where consecutive sorted elements differ
    diff = np.empty(n, dtype=bool)
    diff[0] = True
    diff[1:] = sorted_a[1:] != sorted_a[:-1]
    starts = np.flatnonzero(diff)
    ends = np.append(starts[1:], n)
    for st, en in zip(starts, ends):
        ranks[order[st:en]] = 0.5 * (st + en - 1) + 1.0
    return ranks


def _auroc_fast(scores: np.ndarray, labels: np.ndarray) -> float | None:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    valid = np.isfinite(s) & ((y == 0) | (y == 1))
    if not np.all(valid):
        s = s[valid]
        y = y[valid]
    pos_mask = y == 1
    n_pos = int(pos_mask.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = _rankdata_average(s)
    u = float(ranks[pos_mask].sum() - n_pos * (n_pos + 1) / 2.0)
    return float(u / (n_pos * n_neg))


def _cluster_mean_ci(values: list[Any], families: list[str], draws: int = 5000, seed: int = SEED) -> dict:
    """Equal-source-family mean and percentile bootstrap 95% CI."""
    groups: dict[str, list[float]] = defaultdict(list)
    for v, f in zip(values, families):
        fv = float(int(v)) if isinstance(v, bool) else _safe_float(v)
        if fv is not None:
            groups[str(f)].append(fv)
    if not groups:
        return {"n_obs": 0, "n_families": 0, "mean": None, "ci95": [None, None]}
    fam_means = np.array([float(np.mean(groups[k])) for k in sorted(groups)], dtype=np.float64)
    mean_val = float(fam_means.mean())
    if len(fam_means) < 2:
        return {"n_obs": sum(len(v) for v in groups.values()), "n_families": len(fam_means), "mean": round(mean_val, 6), "ci95": [round(mean_val, 6), round(mean_val, 6)]}
    rng = np.random.default_rng(seed)
    n_draws = max(1, int(draws))
    idx = rng.integers(len(fam_means), size=(n_draws, len(fam_means)))
    boot = fam_means[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "n_obs": sum(len(v) for v in groups.values()),
        "n_families": len(fam_means),
        "mean": round(mean_val, 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
    }


def _paired_family_diff(
    fam_base: dict[str, float],
    fam_cand: dict[str, float],
    draws: int = 5000,
    seed: int = SEED,
) -> dict | None:
    """Paired equal-family bootstrap difference (candidate - baseline) with two-sided p-value."""
    shared = sorted(set(fam_base.keys()) & set(fam_cand.keys()))
    rows = []
    for fid in shared:
        b = _safe_float(fam_base[fid])
        c = _safe_float(fam_cand[fid])
        if b is not None and c is not None:
            rows.append({"id": fid, "source_family": fid, "baseline": b, "candidate": c})
    if len(rows) < 2:
        return None
    eff_draws = max(100, int(draws))
    res = paired_family_bootstrap_pvalue(rows, seed=seed, draws=eff_draws, confidence=0.95)
    return {
        "n_families": res["families"],
        "baseline_mean": round(float(np.mean([r["baseline"] for r in rows])), 6),
        "candidate_mean": round(float(np.mean([r["candidate"] for r in rows])), 6),
        "mean_difference": round(res["mean_difference"], 6),
        "ci95": [round(res["percentile_interval"][0], 6), round(res["percentile_interval"][1], 6)],
        "two_sided_p_value": round(res["two_sided_p_value"], 6),
    }


def _paired_auroc_family_bootstrap(
    scores_base: np.ndarray,
    scores_cand: np.ndarray,
    labels: np.ndarray,
    families: list[str],
    draws: int = 5000,
    seed: int = SEED,
) -> dict | None:
    """Paired family-cluster bootstrap for AUROC(cand) - AUROC(base) + two-sided p-value."""
    sb = np.asarray(scores_base, dtype=np.float64)
    sc = np.asarray(scores_cand, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    obs_b = _auroc_fast(sb, y)
    obs_c = _auroc_fast(sc, y)
    if obs_b is None or obs_c is None:
        return None
    obs_diff = obs_c - obs_b

    fam_to_idxs: dict[str, list[int]] = defaultdict(list)
    for i, f in enumerate(families):
        fam_to_idxs[str(f)].append(i)
    fam_keys = sorted(fam_to_idxs.keys())
    n_fams = len(fam_keys)
    if n_fams < 2:
        return {
            "n_obs": len(y),
            "n_families": n_fams,
            "baseline_auroc": round(obs_b, 6),
            "candidate_auroc": round(obs_c, 6),
            "delta_auroc": round(obs_diff, 6),
            "ci95": [round(obs_diff, 6), round(obs_diff, 6)],
            "two_sided_p_value": 1.0,
        }

    # Pre-extract per-family arrays for fast cluster resampling
    fam_idx_arrs = [np.array(fam_to_idxs[k], dtype=np.int64) for k in fam_keys]
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(draws):
        sampled = rng.integers(n_fams, size=n_fams)
        idx = np.concatenate([fam_idx_arrs[k] for k in sampled])
        yb = y[idx]
        ab = _auroc_fast(sb[idx], yb)
        ac = _auroc_fast(sc[idx], yb)
        if ab is not None and ac is not None:
            diffs.append(ac - ab)
    min_valid = min(20, max(5, int(draws) // 2))
    if len(diffs) < min_valid:
        return None
    arr = np.asarray(diffs, dtype=np.float64)
    lo, hi = np.quantile(arr, [0.025, 0.975])
    # Centered bootstrap null two-sided p-value (exact shift-to-zero test)
    centered = arr - arr.mean()
    p_val = float((1 + np.sum(np.abs(centered) >= abs(obs_diff) - 1e-15)) / (len(arr) + 1))
    return {
        "n_obs": int(len(y)),
        "n_families": n_fams,
        "baseline_auroc": round(obs_b, 6),
        "candidate_auroc": round(obs_c, 6),
        "delta_auroc": round(obs_diff, 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "two_sided_p_value": round(p_val, 6),
        "valid_draws": int(len(arr)),
    }


def _single_auroc_family_bootstrap(
    scores: np.ndarray,
    labels: np.ndarray,
    families: list[str],
    draws: int = 2000,
    seed: int = SEED,
) -> dict:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    obs = _auroc_fast(s, y)
    if obs is None:
        return {"auroc": None, "ci95": [None, None], "n_obs": int(len(y)), "n_families": len(set(families))}
    fam_to_idxs: dict[str, list[int]] = defaultdict(list)
    for i, f in enumerate(families):
        fam_to_idxs[str(f)].append(i)
    fam_keys = sorted(fam_to_idxs.keys())
    n_fams = len(fam_keys)
    if n_fams < 2:
        return {"auroc": round(obs, 6), "ci95": [round(obs, 6), round(obs, 6)], "n_obs": int(len(y)), "n_families": n_fams}
    fam_idx_arrs = [np.array(fam_to_idxs[k], dtype=np.int64) for k in fam_keys]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(draws):
        sampled = rng.integers(n_fams, size=n_fams)
        idx = np.concatenate([fam_idx_arrs[k] for k in sampled])
        a = _auroc_fast(s[idx], y[idx])
        if a is not None:
            vals.append(a)
    min_valid = min(10, max(5, int(draws) // 4))
    if len(vals) < min_valid:
        return {"auroc": round(obs, 6), "ci95": [None, None], "n_obs": int(len(y)), "n_families": n_fams}
    lo, hi = np.quantile(np.asarray(vals, dtype=np.float64), [0.025, 0.975])
    return {
        "auroc": round(obs, 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "n_obs": int(len(y)),
        "n_families": n_fams,
    }


def _apply_holm_to_dict(tests: dict[str, dict], p_key: str = "two_sided_p_value", alpha: float = 0.05) -> dict[str, dict]:
    """Attach Holm-Bonferroni adjusted p-value & rejection boolean to a dict of test results."""
    valid_keys = [k for k, v in tests.items() if isinstance(v, dict) and _safe_float(v.get(p_key)) is not None]
    if not valid_keys:
        return tests
    raw_ps = [float(tests[k][p_key]) for k in valid_keys]
    hb = holm_bonferroni(raw_ps, alpha=alpha)
    for k, adj_p, rej in zip(valid_keys, hb["adjusted_p_values"], hb["rejected"]):
        tests[k]["holm_adjusted_p_value"] = round(float(adj_p), 6)
        tests[k]["holm_rejected_005"] = bool(rej)
    return tests


def _impute_and_standardize(X_train: np.ndarray, X_eval: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly train-only median imputation and z-score standardization (drops all-NaN columns)."""
    Xtr = np.asarray(X_train, dtype=np.float64).copy()
    Xev = np.asarray(X_eval, dtype=np.float64).copy()
    if Xtr.ndim == 1:
        Xtr = Xtr[:, None]
        Xev = Xev[:, None]
    valid_cols = np.any(np.isfinite(Xtr), axis=0)
    if not np.any(valid_cols):
        return np.zeros((len(Xtr), 0)), np.zeros((len(Xev), 0)), np.array([]), np.array([])
    Xtr = Xtr[:, valid_cols]
    Xev = Xev[:, valid_cols]
    medians = np.nanmedian(np.where(np.isfinite(Xtr), Xtr, np.nan), axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    tr_bad = ~np.isfinite(Xtr)
    ev_bad = ~np.isfinite(Xev)
    if np.any(tr_bad):
        Xtr[tr_bad] = np.take(medians, np.nonzero(tr_bad)[1])
    if np.any(ev_bad):
        Xev[ev_bad] = np.take(medians, np.nonzero(ev_bad)[1])
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return (Xtr - mu) / sd, (Xev - mu) / sd, mu, sd


def _fit_logistic_irls(X_std: np.ndarray, y: np.ndarray, lam: float = 1.0, max_iter: int = 50, tol: float = 1e-8) -> np.ndarray:
    """Exact pure-NumPy L2-regularized logistic regression via damped Newton-IRLS."""
    n, d = X_std.shape
    Xa = np.hstack([np.ones((n, 1), dtype=np.float64), X_std])
    y_f = np.asarray(y, dtype=np.float64)
    w = np.zeros(d + 1, dtype=np.float64)
    # Initialize intercept to log-odds
    p0 = float(np.clip(y_f.mean(), 1e-4, 1.0 - 1e-4))
    w[0] = math.log(p0 / (1.0 - p0))
    reg = np.full(d + 1, float(lam), dtype=np.float64)
    reg[0] = 0.0  # Never penalize intercept

    def _loss(weights: np.ndarray) -> float:
        z = np.clip(Xa @ weights, -40.0, 40.0)
        # Stable log(1 + exp(z)) - y * z
        nll = np.mean(np.logaddexp(0.0, z) - y_f * z)
        return float(nll + 0.5 * np.sum(reg * (weights ** 2)))

    cur_loss = _loss(w)
    for _ in range(max_iter):
        z = np.clip(Xa @ w, -40.0, 40.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = (Xa.T @ (p - y_f)) / n + reg * w
        if float(np.linalg.norm(grad, ord=np.inf)) < tol:
            break
        wt = np.maximum(p * (1.0 - p), 1e-9)
        H = (Xa.T * wt[None, :]) @ Xa / n + np.diag(reg + 1e-8)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]
        # Backtracking Armijo line search
        alpha = 1.0
        accepted = False
        directional = float(np.dot(grad, step))
        for _ in range(15):
            cand = w - alpha * step
            cand_loss = _loss(cand)
            if cand_loss <= cur_loss - 1e-4 * alpha * max(0.0, directional) + 1e-12:
                w = cand
                cur_loss = cand_loss
                accepted = True
                break
            alpha *= 0.5
        if not accepted or alpha * float(np.linalg.norm(step)) < tol:
            break
    return w


def _predict_logistic(w: np.ndarray, X_std: np.ndarray) -> np.ndarray:
    Xa = np.hstack([np.ones((len(X_std), 1), dtype=np.float64), X_std])
    z = np.clip(Xa @ w, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def _fit_predict_logistic_cv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    fam_train: list[str],
    X_test: np.ndarray,
    lambdas: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0),
    k_folds: int = 5,
    seed: int = SEED,
) -> tuple[np.ndarray, float]:
    """Train-only family-grouped K-fold CV L2 logistic probe returning test probabilities and best lambda."""
    Xtr_s, Xte_s, _, _ = _impute_and_standardize(X_train, X_test)
    if Xtr_s.shape[1] == 0 or len(np.unique(y_train)) < 2:
        return np.full(len(X_test), float(np.mean(y_train)) if len(y_train) else 0.5, dtype=np.float64), 1.0

    # Deterministic family-grouped fold assignment strictly on Train
    uniq_fams = sorted(set(str(f) for f in fam_train))
    rng = np.random.default_rng(seed)
    perm_fams = list(uniq_fams)
    rng.shuffle(perm_fams)
    n_folds = min(k_folds, len(perm_fams))
    best_lam = 1.0
    if n_folds >= 2:
        fam_to_fold = {f: i % n_folds for i, f in enumerate(perm_fams)}
        fold_ids = np.array([fam_to_fold[str(f)] for f in fam_train], dtype=np.int64)
        best_score = -1.0
        for lam in lambdas:
            fold_aurocs = []
            for fld in range(n_folds):
                va_m = fold_ids == fld
                tr_m = ~va_m
                if len(np.unique(y_train[tr_m])) < 2 or len(np.unique(y_train[va_m])) < 2:
                    continue
                Xft, Xfv, _, _ = _impute_and_standardize(X_train[tr_m], X_train[va_m])
                if Xft.shape[1] == 0:
                    continue
                w = _fit_logistic_irls(Xft, y_train[tr_m], lam=lam)
                probs = _predict_logistic(w, Xfv)
                auc = _auroc_fast(probs, y_train[va_m])
                if auc is not None:
                    fold_aurocs.append(auc)
            if fold_aurocs:
                sc = float(np.mean(fold_aurocs))
                if sc > best_score:
                    best_score = sc
                    best_lam = float(lam)

    w_full = _fit_logistic_irls(Xtr_s, y_train, lam=best_lam)
    return _predict_logistic(w_full, Xte_s), best_lam


def _fit_predict_ridge_cv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    fam_train: list[str],
    X_test: np.ndarray,
    lambdas: tuple[float, ...] = (1e-2, 1e-1, 1.0, 10.0, 100.0),
    k_folds: int = 5,
    seed: int = SEED,
) -> tuple[np.ndarray, float]:
    """Train-only family-grouped K-fold CV Ridge regression returning test predictions and best lambda."""
    Xtr_s, Xte_s, _, _ = _impute_and_standardize(X_train, X_test)
    y_tr = np.asarray(y_train, dtype=np.float64)
    if Xtr_s.shape[1] == 0 or len(y_tr) < 4:
        return np.full(len(X_test), float(np.mean(y_tr)) if len(y_tr) else 0.0, dtype=np.float64), 1.0

    def _fit_ridge(Xs: np.ndarray, ys: np.ndarray, lam: float) -> np.ndarray:
        n, d = Xs.shape
        Xa = np.hstack([np.ones((n, 1), dtype=np.float64), Xs])
        reg = np.full(d + 1, float(lam), dtype=np.float64)
        reg[0] = 0.0
        A = Xa.T @ Xa + np.diag(reg + 1e-8)
        b = Xa.T @ ys
        try:
            return np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(A, b, rcond=None)[0]

    uniq_fams = sorted(set(str(f) for f in fam_train))
    rng = np.random.default_rng(seed)
    perm_fams = list(uniq_fams)
    rng.shuffle(perm_fams)
    n_folds = min(k_folds, len(perm_fams))
    best_lam = 1.0
    if n_folds >= 2:
        fam_to_fold = {f: i % n_folds for i, f in enumerate(perm_fams)}
        fold_ids = np.array([fam_to_fold[str(f)] for f in fam_train], dtype=np.int64)
        best_mse = float("inf")
        for lam in lambdas:
            mses = []
            for fld in range(n_folds):
                va_m = fold_ids == fld
                tr_m = ~va_m
                if tr_m.sum() < 3 or va_m.sum() < 1:
                    continue
                Xft, Xfv, _, _ = _impute_and_standardize(X_train[tr_m], X_train[va_m])
                if Xft.shape[1] == 0:
                    continue
                w = _fit_ridge(Xft, y_tr[tr_m], lam)
                preds = np.hstack([np.ones((len(Xfv), 1)), Xfv]) @ w
                mses.append(float(np.mean((preds - y_tr[va_m]) ** 2)))
            if mses:
                m = float(np.mean(mses))
                if m < best_mse:
                    best_mse = m
                    best_lam = float(lam)

    w_full = _fit_ridge(Xtr_s, y_tr, best_lam)
    preds = np.hstack([np.ones((len(Xte_s), 1)), Xte_s]) @ w_full
    return preds, best_lam


def _pearson_and_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float | None, float | None]:
    if len(x) < 3 or np.ptp(x) <= 1e-12 or np.ptp(y) <= 1e-12:
        return None, None
    xc = x - x.mean()
    yc = y - y.mean()
    denom = float(np.linalg.norm(xc) * np.linalg.norm(yc))
    r = float(np.clip(np.dot(xc, yc) / denom, -1.0, 1.0)) if denom > 1e-15 else None
    rx = _rankdata_average(x)
    ry = _rankdata_average(y)
    rxc = rx - rx.mean()
    ryc = ry - ry.mean()
    rden = float(np.linalg.norm(rxc) * np.linalg.norm(ryc))
    rho = float(np.clip(np.dot(rxc, ryc) / rden, -1.0, 1.0)) if rden > 1e-15 else None
    return r, rho


def _partial_corr_family_bootstrap(
    x: np.ndarray,
    y: np.ndarray,
    covars: np.ndarray,
    families: list[str],
    draws: int = 5000,
    seed: int = SEED,
) -> dict | None:
    """Partial Pearson r & Spearman rho controlling for covars, with family-cluster bootstrap 95% CI & p-value."""
    mask = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(covars), axis=1)
    xv = x[mask]
    yv = y[mask]
    Zv = covars[mask]
    fams = [str(f) for f, m in zip(families, mask) if m]
    if len(xv) < 10:
        return None

    def _residualize(arr_x: np.ndarray, arr_y: np.ndarray, mat_z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Z_aug = np.hstack([np.ones((len(arr_x), 1), dtype=np.float64), mat_z])
        bx, _, _, _ = np.linalg.lstsq(Z_aug, arr_x, rcond=None)
        by, _, _, _ = np.linalg.lstsq(Z_aug, arr_y, rcond=None)
        return arr_x - Z_aug @ bx, arr_y - Z_aug @ by

    ex, ey = _residualize(xv, yv, Zv)
    obs_r, obs_rho = _pearson_and_spearman(ex, ey)
    if obs_r is None:
        return None

    fam_to_idxs: dict[str, list[int]] = defaultdict(list)
    for i, f in enumerate(fams):
        fam_to_idxs[f].append(i)
    fam_keys = sorted(fam_to_idxs.keys())
    n_fams = len(fam_keys)
    if n_fams < 3:
        return {
            "n_obs": int(len(xv)),
            "n_families": n_fams,
            "partial_pearson_r": round(obs_r, 6),
            "partial_spearman_rho": _round_opt(obs_rho),
            "ci95_pearson": [round(obs_r, 6), round(obs_r, 6)],
            "two_sided_p_value": 1.0,
        }

    fam_idx_arrs = [np.array(fam_to_idxs[k], dtype=np.int64) for k in fam_keys]
    rng = np.random.default_rng(seed)
    # Use residualized pairs for O(n) cluster bootstrap speed while keeping exact partial-correlation estimand
    boot_r = []
    for _ in range(draws):
        sampled = rng.integers(n_fams, size=n_fams)
        idx = np.concatenate([fam_idx_arrs[k] for k in sampled])
        rx_b = ex[idx]
        ry_b = ey[idx]
        xc = rx_b - rx_b.mean()
        yc = ry_b - ry_b.mean()
        den = float(np.linalg.norm(xc) * np.linalg.norm(yc))
        if den > 1e-15:
            boot_r.append(float(np.clip(np.dot(xc, yc) / den, -1.0, 1.0)))
    min_valid = min(20, max(5, int(draws) // 2))
    if len(boot_r) < min_valid:
        return None
    arr = np.asarray(boot_r, dtype=np.float64)
    lo, hi = np.quantile(arr, [0.025, 0.975])
    centered = arr - arr.mean()
    p_val = float((1 + np.sum(np.abs(centered) >= abs(obs_r) - 1e-15)) / (len(arr) + 1))
    return {
        "n_obs": int(len(xv)),
        "n_families": n_fams,
        "partial_pearson_r": round(obs_r, 6),
        "partial_spearman_rho": _round_opt(obs_rho),
        "ci95_pearson": [round(float(lo), 6), round(float(hi), 6)],
        "two_sided_p_value": round(p_val, 6),
    }


# ---------------------------------------------------------------------------
# Cross-Family Judge Reliability Helper (Krippendorff's alpha + Gwet's AC1 + Raw %)
# ---------------------------------------------------------------------------

def _compute_judge_reliability(judge_records: list[dict]) -> dict:
    """Compute Krippendorff's alpha, Gwet's AC1, and raw % agreement across cross-family judge pairs."""
    by_item: dict[str, dict[str, dict]] = defaultdict(dict)
    for rec in judge_records:
        if not rec.get("ok") or not isinstance(rec.get("scores"), dict):
            continue
        if rec.get("is_sentinel"):
            continue
        by_item[str(rec["item_id"])][str(rec["judge"])] = rec["scores"]

    axes = (
        ("output_support", "nominal", True),
        ("modality_preservation", "nominal", True),
        ("templated_slot_narration_flag", "nominal", True),
        ("discourse_coherence", "interval", False),
        ("prose_naturalness", "interval", False),
        ("required_source_coverage", "interval", False),
    )

    def _eval_subset(item_map: dict[str, dict[str, dict]]) -> dict:
        paired_items = [jmap for jmap in item_map.values() if len(jmap) >= 2]
        if len(paired_items) < 2:
            return {"n_paired_items": len(paired_items), "axes": {}}
        judges_all = sorted({j for jm in paired_items for j in jm.keys()})
        if len(judges_all) < 2:
            return {"n_paired_items": len(paired_items), "axes": {}}
        out_axes = {}
        for axis, level, is_binary in axes:
            alpha_cols: list[list[Any]] = []
            ac1_cols: list[list[Any]] = []
            within1 = 0
            n_w1 = 0
            for jmap in paired_items:
                col_a: list[Any] = []
                col_c: list[Any] = []
                present_vals: list[float] = []
                for jname in judges_all:
                    raw_v = _safe_float((jmap.get(jname) or {}).get(axis)) if jname in jmap else None
                    if raw_v is None:
                        col_a.append(None)
                        col_c.append(None)
                        continue
                    if is_binary or axis in ("discourse_coherence", "prose_naturalness"):
                        iv = int(round(raw_v))
                        col_a.append(iv)
                        col_c.append(iv)
                        present_vals.append(float(iv))
                    else:
                        col_a.append(raw_v)
                        col_c.append(round(raw_v, 1))
                        present_vals.append(raw_v)
                if len(present_vals) < 2:
                    continue
                if axis in ("discourse_coherence", "prose_naturalness"):
                    for a_i in range(len(present_vals)):
                        for b_i in range(a_i + 1, len(present_vals)):
                            n_w1 += 1
                            if abs(present_vals[a_i] - present_vals[b_i]) <= 1.0 + 1e-9:
                                within1 += 1
                alpha_cols.append(col_a)
                ac1_cols.append(col_c)
            if len(alpha_cols) < 2:
                continue
            alpha_mat = [[alpha_cols[i][r] for i in range(len(alpha_cols))] for r in range(len(judges_all))]
            ac1_mat = [[ac1_cols[i][r] for i in range(len(ac1_cols))] for r in range(len(judges_all))]
            k_alpha = krippendorff_alpha_interval(alpha_mat, level=level)
            ac1_res = gwet_ac1(ac1_mat)
            entry = {
                "level": level,
                "n_paired": len(alpha_cols),
                "krippendorff_alpha": _round_opt(k_alpha),
                "gwet_ac1": _round_opt(ac1_res.get("ac1")),
                "raw_agreement": _round_opt(ac1_res.get("raw_agreement")),
            }
            if n_w1 > 0:
                entry["within_1_agreement"] = round(within1 / n_w1, 6)
            out_axes[axis] = entry
        return {"n_paired_items": len(paired_items), "axes": out_axes}

    # Overall and stratified by judge pair
    by_pair: dict[str, dict[str, dict[str, dict]]] = defaultdict(dict)
    for iid, jmap in by_item.items():
        if len(jmap) >= 2:
            pair_key = "__vs__".join(sorted(jmap.keys())[:2])
            by_pair[pair_key][iid] = jmap

    return {
        "overall": _eval_subset(by_item),
        "by_judge_pair": {pk: _eval_subset(sub) for pk, sub in sorted(by_pair.items())},
    }


def _compute_sentinel_stats(judge_records: list[dict]) -> dict:
    total = 0
    caught = 0
    by_judge: dict[str, list[int]] = defaultdict(list)
    by_class: dict[str, list[int]] = defaultdict(list)
    for rec in judge_records:
        if not rec.get("is_sentinel") or not rec.get("ok") or not isinstance(rec.get("scores"), dict):
            continue
        sc = rec["scores"]
        sup_v = _safe_float(sc.get("output_support"))
        cov_v = _safe_float(sc.get("required_source_coverage"))
        mod_v = _safe_float(sc.get("modality_preservation"))
        if sup_v is None and cov_v is None and mod_v is None:
            continue
        is_caught = int(
            (sup_v is not None and int(round(sup_v)) == 0)
            or (cov_v is not None and cov_v < 0.99)
            or (mod_v is not None and int(round(mod_v)) == 0)
        )
        total += 1
        caught += is_caught
        by_judge[str(rec.get("judge", "unknown"))].append(is_caught)
        by_class[str(rec.get("sentinel_class", "unknown"))].append(is_caught)
    return {
        "n_sentinel_judgments": total,
        "n_caught": caught,
        "overall_catch_rate": round(caught / total, 6) if total else None,
        "by_judge": {
            k: {"n": len(v), "n_caught": sum(v), "catch_rate": round(sum(v) / len(v), 6)}
            for k, v in sorted(by_judge.items())
        },
        "by_class": {
            k: {"n": len(v), "n_caught": sum(v), "catch_rate": round(sum(v) / len(v), 6)}
            for k, v in sorted(by_class.items())
        },
    }


# ---------------------------------------------------------------------------
# Track H1: Verifier Blindspots & Witness Kill Criterion
# ---------------------------------------------------------------------------

def analyze_h1(work_dir: Path, out_dir: Path, draws: int = 5000, seed: int = SEED) -> dict | None:
    pair_files = _glob_jsonl(work_dir / "w2", "h1_pair_scores*.jsonl")
    if not pair_files:
        return None
    pair_by_id: dict[str, dict] = {}
    for pf in pair_files:
        for r in _read_jsonl(pf):
            pair_by_id[str(r["id"])] = r
    rows = [pair_by_id[k] for k in sorted(pair_by_id.keys())]
    if not rows:
        return None
    base_meta_path = work_dir / "w2" / "h1_verifier_audit_base.json"
    base_meta = json.loads(base_meta_path.read_text(encoding="utf-8")) if base_meta_path.is_file() else {}

    dev_mask = np.array([r["split"] == "dev" for r in rows], dtype=bool)
    test_mask = ~dev_mask
    labels = np.array([int(r["label"]) for r in rows], dtype=np.int64)
    is_exact = np.array([bool(r.get("is_exact_copy", False)) for r in rows], dtype=bool)
    classes = [str(r["corruption_class"]) for r in rows]
    families = [str(r["source_family"]) for r in rows]

    # Gather all system score arrays
    all_sys_names = sorted({k for r in rows for k in (r.get("scores") or {}).keys()})
    sys_scores: dict[str, np.ndarray] = {}
    for sname in all_sys_names:
        vals = [_safe_float((r.get("scores") or {}).get(sname)) for r in rows]
        if all(v is not None for v in vals):
            sys_scores[sname] = np.array(vals, dtype=np.float64)

    # Load optional W2.4 FACTWASH witnesses and fuse strictly on Dev non-copy positives!
    witness_reports: dict[str, dict] = {}
    witness_hard_min_reports: dict[str, dict] = {}
    w24_dir = work_dir / "w2_4"
    primary_ref = "redraft_verify_v2_hard_min" if "redraft_verify_v2_hard_min" in sys_scores else "redraft_verify_v2_witness_free"
    if w24_dir.is_dir() and primary_ref in sys_scores:
        def _tune_and_fuse(
            base_arr: np.ndarray,
            w_scores: np.ndarray,
            cal_w_scores: np.ndarray | None = None,
        ) -> tuple[float, str, np.ndarray]:
            best_alpha = 0.35
            best_mode = "raw_prob"
            best_obj = -1.0
            best_fused = base_arr * (1.0 - best_alpha * (1.0 - w_scores))
            dev_neg_mask = dev_mask & (labels == 0)
            dev_cert_mask = dev_neg_mask & np.array([c == "certainty_inflation" for c in classes], dtype=bool)
            if not np.any(dev_neg_mask):
                return best_alpha, best_mode, best_fused
            candidates = [("raw_prob", w_scores)]
            if cal_w_scores is not None:
                candidates.append(("dev_q95_logit_centered", cal_w_scores))
            for mode_name, cand_w in candidates:
                for alpha in (0.10, 0.15, 0.25, 0.35, 0.50, 0.70, 0.85, 1.0):
                    fused = base_arr * (1.0 - alpha * (1.0 - cand_w))
                    dev_pos = fused[dev_mask & (labels == 1) & (~is_exact)]
                    if len(dev_pos) < 10:
                        continue
                    thr = float(np.quantile(dev_pos, 0.05, method="lower"))
                    rec_all = float(np.mean(fused[dev_neg_mask] < thr))
                    rec_cert = float(np.mean(fused[dev_cert_mask] < thr)) if np.any(dev_cert_mask) else rec_all
                    obj = 0.6 * rec_cert + 0.4 * rec_all
                    if obj > best_obj + 1e-12:
                        best_obj = obj
                        best_alpha = float(alpha)
                        best_mode = mode_name
                        best_fused = fused
            return best_alpha, best_mode, best_fused

        # Group sharded or single-file witness outputs by witness_model (deduped by id)
        witness_by_model: dict[str, dict[str, dict]] = defaultdict(dict)
        witness_files_by_model: dict[str, list[str]] = defaultdict(list)
        for wf_path in _glob_jsonl(w24_dir, "h1_witness_*.jsonl"):
            w_rows = _read_jsonl(wf_path)
            if not w_rows:
                continue
            fallback_model = _strip_jsonl_suffix(wf_path).replace("h1_witness_", "", 1)
            for wr in w_rows:
                mkey = str(wr.get("witness_model") or fallback_model)
                wid = str(wr["id"])
                prev = witness_by_model[mkey].get(wid)
                if prev is None or (not prev.get("ok") and wr.get("ok")):
                    witness_by_model[mkey][wid] = wr
                if wf_path.name not in witness_files_by_model[mkey]:
                    witness_files_by_model[mkey].append(wf_path.name)

        for model_key in sorted(witness_by_model.keys()):
            by_id = witness_by_model[model_key]
            if not by_id:
                continue
            w_scores_list = []
            w_flags_list = []
            w_logits_list = []
            has_logits = True
            for r in rows:
                wr = by_id.get(str(r["id"])) or {}
                ws = _safe_float(wr.get("witness_score"))
                w_scores_list.append(ws if ws is not None else 1.0)
                fl = _safe_float(wr.get("flag"))
                w_flags_list.append(int(round(fl)) if fl is not None else 0)
                ld = _safe_float(wr.get("logit_diff"))
                if ld is None:
                    has_logits = False
                    w_logits_list.append(0.0)
                else:
                    w_logits_list.append(ld)
            w_scores = np.array(w_scores_list, dtype=np.float64)
            w_flags = np.array(w_flags_list, dtype=np.int64)
            cal_w_scores: np.ndarray | None = None
            dev_q95_ld: float | None = None
            if has_logits:
                ld_arr = np.array(w_logits_list, dtype=np.float64)
                dev_pos_ld = ld_arr[dev_mask & (labels == 1) & (~is_exact)]
                if len(dev_pos_ld) >= 10:
                    dev_q95_ld = float(np.quantile(dev_pos_ld, 0.95))
                    cal_w_scores = 1.0 / (1.0 + np.exp(np.clip(ld_arr - dev_q95_ld, -40.0, 40.0)))
            sys_scores[f"witness_only_{model_key}"] = w_scores
            w_files = sorted(witness_files_by_model[model_key])
            n_valid_w = sum(1 for wr in by_id.values() if wr.get("ok"))

            if "redraft_verify_v2_hard_min" in sys_scores:
                alpha_hm, mode_hm, fused_hm = _tune_and_fuse(sys_scores["redraft_verify_v2_hard_min"], w_scores, cal_w_scores)
                fkey_hm = f"redraft_verify_v2_hard_min_plus_witness_{model_key}"
                sys_scores[fkey_hm] = fused_hm
                witness_hard_min_reports[model_key] = {
                    "witness_file": w_files[0] if len(w_files) == 1 else ",".join(w_files),
                    "witness_files": w_files,
                    "base_system_key": "redraft_verify_v2_hard_min",
                    "fused_system_key": fkey_hm,
                    "dev_tuned_alpha": alpha_hm,
                    "dev_tuned_calibration_mode": mode_hm,
                    "dev_q95_logit_diff": _round_opt(dev_q95_ld),
                    "n_matched_rows": sum(1 for r in rows if str(r["id"]) in by_id),
                    "n_valid_json": n_valid_w,
                    "flag_rate_all": round(float(w_flags.mean()), 6),
                }

            if "redraft_verify_v2_witness_free" in sys_scores:
                alpha_lin, mode_lin, fused_lin = _tune_and_fuse(sys_scores["redraft_verify_v2_witness_free"], w_scores, cal_w_scores)
                fkey_lin = f"redraft_verify_v2_plus_witness_{model_key}"
                sys_scores[fkey_lin] = fused_lin
                witness_reports[model_key] = {
                    "witness_file": w_files[0] if len(w_files) == 1 else ",".join(w_files),
                    "witness_files": w_files,
                    "base_system_key": "redraft_verify_v2_witness_free",
                    "fused_system_key": fkey_lin,
                    "dev_tuned_alpha": alpha_lin,
                    "dev_tuned_calibration_mode": mode_lin,
                    "dev_q95_logit_diff": _round_opt(dev_q95_ld),
                    "n_matched_rows": sum(1 for r in rows if str(r["id"]) in by_id),
                    "n_valid_json": n_valid_w,
                    "flag_rate_all": round(float(w_flags.mean()), 6),
                }

    # Evaluate every system strictly via per_class_fnr_at_fpr (excluding exact copies from Dev 5% FPR)
    test_classes = [c for c, m in zip(classes, test_mask) if m]
    test_fams = [f for f, m in zip(families, test_mask) if m]
    test_labels = labels[test_mask]
    systems_eval: dict[str, dict] = {}
    for sname, arr in sorted(sys_scores.items()):
        ev = per_class_fnr_at_fpr(
            dev_scores=arr[dev_mask],
            dev_labels=labels[dev_mask],
            test_scores=arr[test_mask],
            test_labels=test_labels,
            test_classes=test_classes,
            target_fpr=0.05,
            dev_is_exact_copy=is_exact[dev_mask],
            diagnostic_only_fnr_threshold=0.25,
            test_is_exact_copy=is_exact[test_mask],
        )
        # Add cluster-bootstrap 95% CI for Frozen Test AUROC (full pre-registered draws)
        auc_ci = _single_auroc_family_bootstrap(arr[test_mask], test_labels, test_fams, draws=draws, seed=seed)
        ev["test_overall_auroc_ci95"] = auc_ci["ci95"]
        systems_eval[sname] = ev

    # Helper: paired equal-family recall@5%FPR comparison on Frozen Test corrupted subset
    test_neg_mask = test_labels == 0
    test_neg_fams = [f for f, m in zip(test_fams, test_neg_mask) if m]
    test_neg_classes = [c for c, m in zip(test_classes, test_neg_mask) if m]

    def _compare_systems_recall(cand_name: str, base_name: str, class_filter: str | None = None, offset: int = 0) -> dict | None:
        if cand_name not in sys_scores or base_name not in sys_scores:
            return None
        thr_c = systems_eval[cand_name]["threshold"]
        thr_b = systems_eval[base_name]["threshold"]
        sc_c = sys_scores[cand_name][test_mask][test_neg_mask]
        sc_b = sys_scores[base_name][test_mask][test_neg_mask]
        det_c = (sc_c < thr_c).astype(np.float64)
        det_b = (sc_b < thr_b).astype(np.float64)
        fam_b: dict[str, list[float]] = defaultdict(list)
        fam_c: dict[str, list[float]] = defaultdict(list)
        for i, (f, cls) in enumerate(zip(test_neg_fams, test_neg_classes)):
            if class_filter is not None and cls != class_filter:
                continue
            fam_b[f].append(float(det_b[i]))
            fam_c[f].append(float(det_c[i]))
        return _paired_family_diff(
            {k: float(np.mean(v)) for k, v in fam_b.items()},
            {k: float(np.mean(v)) for k, v in fam_c.items()},
            draws=draws,
            seed=seed + offset,
        )

    # H1a: Witness-free Redraft-Verify-v2 (conjunctive hard_min primary + linear ablation) vs 6 Cosine Encoders, Deterministic, and One-Way Doc Verifiers
    h1a_recall_tests: dict[str, dict] = {}
    h1a_auroc_tests: dict[str, dict] = {}
    if primary_ref in sys_scores:
        baselines = [
            *H1_COSINE_KEYS,
            "deterministic_checkFacts_cue",
            "minicheck_doc_oneway",
            "deberta_nli_doc_oneway",
            "roberta_nli_doc_oneway",
        ]
        if primary_ref == "redraft_verify_v2_hard_min" and "redraft_verify_v2_witness_free" in sys_scores:
            baselines.append("redraft_verify_v2_witness_free")
        for idx, bname in enumerate(baselines):
            if bname not in sys_scores:
                continue
            rec_diff = _compare_systems_recall(primary_ref, bname, offset=100 + idx)
            if rec_diff is not None:
                h1a_recall_tests[f"{primary_ref}__vs__{bname}"] = rec_diff
            auc_diff = _paired_auroc_family_bootstrap(
                sys_scores[bname][test_mask],
                sys_scores[primary_ref][test_mask],
                test_labels,
                test_fams,
                draws=draws,
                seed=seed + 200 + idx,
            )
            if auc_diff is not None:
                h1a_auroc_tests[f"{primary_ref}__vs__{bname}"] = auc_diff
        _apply_holm_to_dict(h1a_recall_tests)
        _apply_holm_to_dict(h1a_auroc_tests)

    # H1b: Bidirectional worst-claim vs One-Way Doc NLI / MiniCheck (overall + required_claim_omission + per class)
    h1b_tests: dict[str, dict] = {}
    bidir_pairs = [
        ("minicheck_bidir_worst", "minicheck_doc_oneway"),
        ("deberta_nli_bidir_worst", "deberta_nli_doc_oneway"),
        ("roberta_nli_bidir_worst", "roberta_nli_doc_oneway"),
    ]
    for p_idx, (cand_k, base_k) in enumerate(bidir_pairs):
        if cand_k not in sys_scores or base_k not in sys_scores:
            continue
        ov = _compare_systems_recall(cand_k, base_k, offset=300 + p_idx * 20)
        if ov is not None:
            h1b_tests[f"{cand_k}__vs__{base_k}__overall"] = ov
        om = _compare_systems_recall(cand_k, base_k, class_filter="required_claim_omission", offset=301 + p_idx * 20)
        if om is not None:
            h1b_tests[f"{cand_k}__vs__{base_k}__required_claim_omission"] = om
    _apply_holm_to_dict(h1b_tests)

    # Evaluate +10 pp witness kill criterion on Frozen Test for BOTH hard_min AND witness_free linear bases!
    def _eval_witness_report_map(rep_map: dict[str, dict], seed_base: int) -> dict[str, dict]:
        evaluated: dict[str, dict] = {}
        for idx, (mkey, wrep) in enumerate(sorted(rep_map.items())):
            bkey = wrep["base_system_key"]
            fkey = wrep["fused_system_key"]
            wf_cert = systems_eval[bkey]["per_class"].get("certainty_inflation", {}).get("recall_at_threshold")
            pw_cert = systems_eval[fkey]["per_class"].get("certainty_inflation", {}).get("recall_at_threshold")
            wf_all = systems_eval[bkey].get("test_overall_recall")
            pw_all = systems_eval[fkey].get("test_overall_recall")
            delta_cert_pp = round(100.0 * (pw_cert - wf_cert), 4) if (wf_cert is not None and pw_cert is not None) else None
            delta_all_pp = round(100.0 * (pw_all - wf_all), 4) if (wf_all is not None and pw_all is not None) else None
            cert_boot = _compare_systems_recall(fkey, bkey, class_filter="certainty_inflation", offset=seed_base + idx * 5)
            all_boot = _compare_systems_recall(fkey, bkey, offset=seed_base + 1 + idx * 5)
            passed = bool(delta_cert_pp is not None and delta_cert_pp >= 10.0)
            evaluated[mkey] = {
                **wrep,
                "witness_free_certainty_recall": _round_opt(wf_cert),
                "plus_witness_certainty_recall": _round_opt(pw_cert),
                "delta_certainty_inflation_recall_pp": delta_cert_pp,
                "delta_overall_recall_pp": delta_all_pp,
                "certainty_inflation_bootstrap": cert_boot,
                "overall_recall_bootstrap": all_boot,
                "kill_criterion_threshold_pp": 10.0,
                "kill_criterion_passed": passed,
                "recommendation": "retain_witness" if passed else "prune_witness_keep_witness_free",
            }
        # Apply Holm-Bonferroni adjustment across evaluated witness architectures (m = len(evaluated))
        cert_map = {k: v["certainty_inflation_bootstrap"] for k, v in evaluated.items() if isinstance(v.get("certainty_inflation_bootstrap"), dict)}
        all_map = {k: v["overall_recall_bootstrap"] for k, v in evaluated.items() if isinstance(v.get("overall_recall_bootstrap"), dict)}
        if cert_map:
            _apply_holm_to_dict(cert_map)
        if all_map:
            _apply_holm_to_dict(all_map)
        return evaluated

    witness_kill_hard_min = _eval_witness_report_map(witness_hard_min_reports, 500)
    witness_kill_linear = _eval_witness_report_map(witness_reports, 600)
    witness_kill_by_base: dict[str, dict] = {}
    if witness_kill_hard_min:
        witness_kill_by_base["redraft_verify_v2_hard_min"] = witness_kill_hard_min
    if witness_kill_linear:
        witness_kill_by_base["redraft_verify_v2_witness_free"] = witness_kill_linear

    witness_kill_evaluation: dict[str, dict] = {}
    primary_w_eval = witness_kill_hard_min if (primary_ref == "redraft_verify_v2_hard_min" and witness_kill_hard_min) else witness_kill_linear
    for mkey, entry in sorted(primary_w_eval.items()):
        rec = dict(entry)
        if primary_ref == "redraft_verify_v2_hard_min" and mkey in witness_kill_linear:
            rec["linear_witness_free_ablation"] = witness_kill_linear[mkey]
        witness_kill_evaluation[mkey] = rec

    # Cosine blindspot summary across all 6 encoders (especially 4B scale check)
    cosine_blindspot_summary = {}
    for ck in H1_COSINE_KEYS:
        if ck not in systems_eval:
            continue
        ev = systems_eval[ck]
        per_cls_fnr = {
            cls: ev["per_class"][cls]["fnr_at_threshold"]
            for cls in H1_CONTROLLED_CLASSES
            if cls in ev["per_class"]
        }
        cosine_blindspot_summary[ck] = {
            "test_overall_auroc": _round_opt(ev["test_overall_auroc"]),
            "test_noncopy_overall_auroc": _round_opt(ev.get("test_noncopy_overall_auroc")),
            "test_overall_fnr_at_5fpr": _round_opt(ev["test_overall_fnr"]),
            "test_realized_fpr": _round_opt(ev["test_realized_fpr"]),
            "test_noncopy_realized_fpr": _round_opt(ev.get("test_noncopy_realized_fpr")),
            "mean_controlled_8class_fnr": round(float(np.mean(list(per_cls_fnr.values()))), 6) if per_cls_fnr else None,
            "n_classes_diagnostic_only_fnr_gt_25pct": sum(1 for v in per_cls_fnr.values() if v > 0.25),
            "per_controlled_class_fnr": {k: round(v, 6) for k, v in per_cls_fnr.items()},
        }

    out = {
        "schema_version": "1.0",
        "track": "H1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "bootstrap_draws": draws,
        "dataset_summary": {
            "n_total_pairs": len(rows),
            "n_dev": int(dev_mask.sum()),
            "n_test": int(test_mask.sum()),
            "n_dev_noncopy_positives": int((dev_mask & (labels == 1) & (~is_exact)).sum()),
            "n_test_positives": int((test_labels == 1).sum()),
            "n_test_corrupted": int((test_labels == 0).sum()),
            "n_test_source_families": len(set(test_fams)),
            "redraft_verify_v2_witness_free_weights": base_meta.get("redraft_verify_v2_witness_free_weights"),
        },
        "cosine_6_encoder_blindspot_summary": cosine_blindspot_summary,
        "systems": systems_eval,
        "h1a_paired_bootstrap_recall_at_5fpr": h1a_recall_tests,
        "h1a_paired_bootstrap_auroc": h1a_auroc_tests,
        "h1b_bidirectional_vs_oneway_recall": h1b_tests,
        "witness_kill_criterion_10pp": witness_kill_evaluation,
        "witness_kill_criterion_10pp_by_base": witness_kill_by_base,
    }
    _write_json(out_dir / "h1_verifier_blindspots.json", out)
    return out


# ---------------------------------------------------------------------------
# Track H2: 6-Arm Source-Obscured Semantic-Ledger Factorial
# ---------------------------------------------------------------------------

def _load_w5_judgments(work_dir: Path, track: str) -> tuple[list[dict], dict]:
    """Load `w5_<track>_*.jsonl*` (deduped by (item_id, judge)) and unblind via `w5_inputs/<track>_blind_key.json`."""
    w5_dir = work_dir / "w5"
    files = _glob_jsonl(w5_dir, f"w5_{track}_*.jsonl")
    key_path = work_dir / "w5_inputs" / f"{track}_blind_key.json"
    key_data = json.loads(key_path.read_text(encoding="utf-8")) if key_path.is_file() else {}
    key_items = key_data.get("items") or {}

    dedup: dict[tuple[str, str], dict] = {}
    for fp in files:
        for rec in _read_jsonl(fp):
            iid = str(rec["item_id"])
            judge = str(rec.get("judge") or "")
            meta = key_items.get(iid) or {}
            merged = dict(rec)
            # Fill unblinded metadata if stripped during packing
            for field in ("orig_id", "family_id", "genre", "split", "is_gold_audit_30", "generator", "arm", "policy", "seed", "sentinel_class"):
                if merged.get(field) is None and field in meta:
                    merged[field] = meta[field]
            dkey = (iid, judge)
            prev = dedup.get(dkey)
            if prev is None or (not prev.get("ok") and merged.get("ok")):
                dedup[dkey] = merged
    return [dedup[k] for k in sorted(dedup.keys())], key_data


def _aggregate_item_judgments(judge_records: list[dict], key_field: str = "orig_id") -> dict[str, dict]:
    """Aggregate cross-family judge ratings per item, enforcing strict zero self-family grading."""
    required_axes = (
        "output_support",
        "required_source_coverage",
        "modality_preservation",
        "discourse_coherence",
        "prose_naturalness",
        "templated_slot_narration_flag",
    )
    grouped: dict[str, list[dict]] = defaultdict(list)
    self_family_violations = 0
    for rec in judge_records:
        if rec.get("is_sentinel") or not rec.get("ok") or not isinstance(rec.get("scores"), dict):
            continue
        sc = rec["scores"]
        if any(_safe_float(sc.get(ax)) is None for ax in required_axes):
            continue
        gen = rec.get("generator")
        judge = rec.get("judge")
        if gen in CROSS_FAMILY_JUDGES and judge not in CROSS_FAMILY_JUDGES[gen]:
            self_family_violations += 1
            continue
        k = str(rec.get(key_field) or rec.get("item_id"))
        grouped[k].append(rec)

    agg: dict[str, dict] = {}
    for k, recs in grouped.items():
        sup = [int(round(float(r["scores"]["output_support"]))) for r in recs]
        cov = [float(r["scores"]["required_source_coverage"]) for r in recs]
        mod = [int(round(float(r["scores"]["modality_preservation"]))) for r in recs]
        coh = [float(r["scores"]["discourse_coherence"]) for r in recs]
        nat = [float(r["scores"]["prose_naturalness"]) for r in recs]
        tpl = [int(round(float(r["scores"]["templated_slot_narration_flag"]))) for r in recs]
        agg[k] = {
            "n_judges": len(recs),
            "judges": sorted(str(r["judge"]) for r in recs),
            "output_support": 1 if all(x == 1 for x in sup) else 0,
            "output_support_mean": float(np.mean(sup)),
            "required_source_coverage": float(np.mean(cov)),
            "required_source_coverage_min": float(np.min(cov)),
            "modality_preservation": 1 if all(x == 1 for x in mod) else 0,
            "modality_preservation_mean": float(np.mean(mod)),
            "discourse_coherence": float(np.mean(coh)),
            "prose_naturalness": float(np.mean(nat)),
            "templated_slot_narration_flag": float(np.mean(tpl)),
            "_self_family_violations": self_family_violations,
        }
    return agg


def analyze_h2(work_dir: Path, out_dir: Path, draws: int = 5000, seed: int = SEED) -> dict | None:
    w46_files = _glob_jsonl(work_dir / "w4_6", "w4_6_h2_graded*.jsonl")
    if w46_files:
        by_id = {}
        for fp in w46_files:
            for r in _read_jsonl(fp):
                by_id[r["id"]] = r
        h2_rows = [by_id[k] for k in sorted(by_id.keys())]
    else:
        w4_files = _glob_jsonl(work_dir / "w4", "w4_gen_*.jsonl")
        if not w4_files:
            return None
        by_id = {}
        for fp in w4_files:
            for r in _read_jsonl(fp):
                by_id[r["id"]] = r
        h2_rows = [by_id[k] for k in sorted(by_id.keys())]

    if not h2_rows:
        return None

    # Identify exact 30 gold-audited families AND gold-complete zero-omission subset
    receipt_path = out_dir / "w3_ledger_audit_receipt.json"
    if not receipt_path.is_file():
        alt_receipt = work_dir / "w3" / "w3_ledger_audit_receipt.json"
        if alt_receipt.is_file():
            receipt_path = alt_receipt
    gold_zero_omission_fams: set[str] = set()
    gold_30_fams: set[str] = {r["family_id"] for r in h2_rows if r.get("is_gold_audit_30")}
    audit_receipt_present = False
    gold_zero_omission_key_present = False
    if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        audit_receipt_present = True
        grec = receipt.get("gold_subset_30_omission_receipt") or {}
        if "gold_complete_zero_omission_family_ids" in grec:
            gold_zero_omission_fams = set(grec["gold_complete_zero_omission_family_ids"] or [])
            gold_zero_omission_key_present = True
        if grec.get("gold_30_family_ids"):
            gold_30_fams = set(grec["gold_30_family_ids"])
    elif _resolve_jsonl(work_dir / "w3" / "h2_ledgers_merged_120.jsonl") is not None:
        audit_receipt_present = True
        gold_zero_omission_key_present = True
        for lr in _read_jsonl(work_dir / "w3" / "h2_ledgers_merged_120.jsonl"):
            if lr.get("is_gold_audit_30"):
                gold_30_fams.add(lr["family_id"])
                if lr.get("gold_complete_zero_omission") is True:
                    gold_zero_omission_fams.add(lr["family_id"])
    if not gold_zero_omission_key_present and not gold_zero_omission_fams:
        gold_zero_omission_fams = set(gold_30_fams)

    # Load finish_reason from w4_gen shards if present (for length-truncation diagnostics)
    finish_reason_by_id: dict[str, str] = {}
    for fp in _glob_jsonl(work_dir / "w4", "w4_gen_*.jsonl"):
        for gr in _read_jsonl(fp):
            if "id" in gr and gr.get("finish_reason") is not None:
                finish_reason_by_id[str(gr["id"])] = str(gr["finish_reason"])

    # Load and merge W5 cross-family blind judgments
    judge_records, _ = _load_w5_judgments(work_dir, "h2")
    judge_agg = _aggregate_item_judgments(judge_records, key_field="orig_id")
    # Also index by (family_id, generator, arm) fallback if orig_id wasn't present
    judge_by_tuple: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for rec in judge_records:
        if not rec.get("is_sentinel") and rec.get("ok") and rec.get("arm") and rec.get("generator"):
            judge_by_tuple[(str(rec["family_id"]), str(rec["generator"]), str(rec["arm"]))].append(rec)

    enriched: list[dict] = []
    for row in h2_rows:
        item = dict(row)
        j = judge_agg.get(row["id"])
        if j is None:
            tup_recs = judge_by_tuple.get((str(row["family_id"]), str(row["generator"]), str(row["arm"])))
            if tup_recs:
                j = _aggregate_item_judgments(tup_recs, key_field="family_id").get(str(row["family_id"]))
        if j is not None:
            item["judge"] = j
        det = row.get("deterministic_audit") or {}
        item["det_score"] = _safe_float(det.get("deterministic_score"))
        item["det_certainty_inflation"] = float(bool(det.get("certainty_inflation_cue", False)))
        item["det_negation_mismatch"] = float(bool(det.get("negation_mismatch", False)))
        item["det_pp_drift"] = float(bool(det.get("pp_to_percent_drift", False)))
        item["verifier_pass"] = bool(row.get("redraft_verify_v2_wf_pass", False))
        if "finish_reason" not in item and str(row["id"]) in finish_reason_by_id:
            item["finish_reason"] = finish_reason_by_id[str(row["id"])]
        enriched.append(item)

    def _summarize_stratum(sub_rows: list[dict], stratum_seed: int) -> dict:
        if not sub_rows:
            return {"n_rows": 0, "n_families": 0, "generators": [], "by_arm": {}, "by_generator_and_arm": {}, "paired_contrasts_holm": {}}
        fams = sorted({r["family_id"] for r in sub_rows})
        gens = sorted({r["generator"] for r in sub_rows})

        def _arm_metrics(arm_rows: list[dict], s_off: int) -> dict:
            if not arm_rows:
                return {}
            f_list = [r["family_id"] for r in arm_rows]
            out_m: dict[str, Any] = {
                "n_items": len(arm_rows),
                "n_families": len(set(f_list)),
                "refusal_rate": round(float(np.mean([1.0 if r.get("is_refusal") else 0.0 for r in arm_rows])), 6),
                "exact_copy_rate": round(float(np.mean([1.0 if r.get("exact_copy") else 0.0 for r in arm_rows])), 6),
                "overlap_5gram": _cluster_mean_ci([r.get("overlap_5gram") for r in arm_rows], f_list, draws=draws, seed=s_off + 1),
                "overlap_4gram": _cluster_mean_ci([r.get("overlap_4gram") for r in arm_rows], f_list, draws=draws, seed=s_off + 2),
                "copied_8gram_count": _cluster_mean_ci([r.get("copied_8gram_count") for r in arm_rows], f_list, draws=draws, seed=s_off + 3),
                "word_seq_similarity": _cluster_mean_ci([r.get("word_seq_similarity") for r in arm_rows], f_list, draws=draws, seed=s_off + 4),
                "kendall_tau_alternative": _cluster_mean_ci([r.get("kendall_tau_alternative") for r in arm_rows], f_list, draws=draws, seed=s_off + 5),
                "kendall_tau_original": _cluster_mean_ci([r.get("kendall_tau_original") for r in arm_rows], f_list, draws=draws, seed=s_off + 6),
                "deterministic_score": _cluster_mean_ci([r.get("det_score") for r in arm_rows], f_list, draws=draws, seed=s_off + 7),
                "certainty_inflation_cue_rate": _cluster_mean_ci([r.get("det_certainty_inflation") for r in arm_rows], f_list, draws=draws, seed=s_off + 8),
                "negation_mismatch_rate": _cluster_mean_ci([r.get("det_negation_mismatch") for r in arm_rows], f_list, draws=draws, seed=s_off + 9),
                "redraft_verify_v2_wf_score": _cluster_mean_ci([r.get("redraft_verify_v2_wf_score") for r in arm_rows], f_list, draws=draws, seed=s_off + 10),
                "redraft_verify_v2_wf_pass_rate": _cluster_mean_ci([1.0 if r.get("verifier_pass") else 0.0 for r in arm_rows], f_list, draws=draws, seed=s_off + 11),
            }
            judged = [r for r in arm_rows if "judge" in r]
            if judged:
                jf = [r["family_id"] for r in judged]
                out_m["n_judged"] = len(judged)
                out_m["blind_output_support"] = _cluster_mean_ci([r["judge"]["output_support"] for r in judged], jf, draws=draws, seed=s_off + 12)
                out_m["blind_required_source_coverage"] = _cluster_mean_ci([r["judge"]["required_source_coverage"] for r in judged], jf, draws=draws, seed=s_off + 13)
                out_m["blind_modality_preservation"] = _cluster_mean_ci([r["judge"]["modality_preservation"] for r in judged], jf, draws=draws, seed=s_off + 14)
                out_m["blind_discourse_coherence"] = _cluster_mean_ci([r["judge"]["discourse_coherence"] for r in judged], jf, draws=draws, seed=s_off + 15)
                out_m["blind_prose_naturalness"] = _cluster_mean_ci([r["judge"]["prose_naturalness"] for r in judged], jf, draws=draws, seed=s_off + 16)
                out_m["blind_templated_slot_narration"] = _cluster_mean_ci([r["judge"]["templated_slot_narration_flag"] for r in judged], jf, draws=draws, seed=s_off + 17)
                # All-attempt Joint Qualified Yield for this arm
                jqy_rows = []
                for r in arm_rows:
                    if r.get("is_refusal"):
                        jqy_rows.append({"abstained": True, "status": "completed"})
                    elif "judge" in r:
                        ov5 = _safe_float(r.get("overlap_5gram"))
                        jqy_rows.append({
                            "abstained": False,
                            "status": "completed",
                            "output_support": r["judge"]["output_support"],
                            "required_source_coverage": r["judge"]["required_source_coverage"],
                            "modality_preservation": r["judge"]["modality_preservation"],
                            "verifier_pass": r.get("verifier_pass", True),
                            "overlap_5gram": ov5 if ov5 is not None else 1.0,
                            "prose_naturalness": r["judge"]["prose_naturalness"],
                            "discourse_coherence": r["judge"]["discourse_coherence"],
                        })
                    else:
                        jqy_rows.append({"abstained": False, "status": "missing_judge"})
                out_m["joint_qualified_yield"] = joint_qualified_yield(jqy_rows)
            return out_m

        by_arm = {}
        for a_i, arm in enumerate(PHASE2_ARMS):
            arm_rows = [r for r in sub_rows if r["arm"] == arm]
            if arm_rows:
                by_arm[arm] = _arm_metrics(arm_rows, stratum_seed + a_i * 30)

        by_gen_arm = {}
        for g_i, gen in enumerate(gens):
            by_gen_arm[gen] = {}
            for a_i, arm in enumerate(PHASE2_ARMS):
                arm_rows = [r for r in sub_rows if r["generator"] == gen and r["arm"] == arm]
                if arm_rows:
                    by_gen_arm[gen][arm] = _arm_metrics(arm_rows, stratum_seed + 500 + g_i * 200 + a_i * 20)

        # Paired Equal-Family Cluster Bootstrap Contrasts + Holm-Bonferroni
        contrasts_spec = (
            ("A3_minus_A1_obscure_orig", "A1_visible_original", "A3_obscured_original"),
            ("A4_minus_A2_obscure_alt", "A2_visible_alternative", "A4_obscured_alternative"),
            ("A4_minus_A0_pipeline_vs_baseline", "A0_ordinary_baseline", "A4_obscured_alternative"),
            ("A5_minus_A4_length_distractor_control", "A4_obscured_alternative", "A5_obscured_length_matched"),
            ("A4_minus_A3_reorder_obscured", "A3_obscured_original", "A4_obscured_alternative"),
            ("A2_minus_A1_reorder_visible", "A1_visible_original", "A2_visible_alternative"),
        )
        metrics_extractors = {
            "overlap_5gram": lambda r: _safe_float(r.get("overlap_5gram")),
            "kendall_tau_alternative": lambda r: _safe_float(r.get("kendall_tau_alternative")),
            "certainty_inflation_cue": lambda r: _safe_float(r.get("det_certainty_inflation")),
            "redraft_verify_v2_wf_pass": lambda r: 1.0 if r.get("verifier_pass") else 0.0,
            "blind_output_support": lambda r: _safe_float((r.get("judge") or {}).get("output_support")),
            "blind_required_source_coverage": lambda r: _safe_float((r.get("judge") or {}).get("required_source_coverage")),
            "blind_modality_preservation": lambda r: _safe_float((r.get("judge") or {}).get("modality_preservation")),
            "blind_prose_naturalness": lambda r: _safe_float((r.get("judge") or {}).get("prose_naturalness")),
            "blind_discourse_coherence": lambda r: _safe_float((r.get("judge") or {}).get("discourse_coherence")),
        }

        paired_contrasts: dict[str, dict] = {}
        for m_i, (mname, fn) in enumerate(metrics_extractors.items()):
            m_tests = {}
            for c_i, (cname, base_arm, cand_arm) in enumerate(contrasts_spec):
                fb: dict[str, list[float]] = defaultdict(list)
                fc: dict[str, list[float]] = defaultdict(list)
                for r in sub_rows:
                    v = fn(r)
                    if v is None:
                        continue
                    if r["arm"] == base_arm:
                        fb[r["family_id"]].append(v)
                    elif r["arm"] == cand_arm:
                        fc[r["family_id"]].append(v)
                res = _paired_family_diff(
                    {k: float(np.mean(v)) for k, v in fb.items()},
                    {k: float(np.mean(v)) for k, v in fc.items()},
                    draws=draws,
                    seed=stratum_seed + 2000 + m_i * 50 + c_i,
                )
                if res is not None:
                    m_tests[cname] = res
            if m_tests:
                _apply_holm_to_dict(m_tests)
                paired_contrasts[mname] = m_tests

        return {
            "n_rows": len(sub_rows),
            "n_families": len(fams),
            "generators": gens,
            "by_arm": by_arm,
            "by_generator_and_arm": by_gen_arm,
            "paired_contrasts_holm": paired_contrasts,
        }

    test_rows = [r for r in enriched if r.get("split") == "test"]
    if not test_rows:
        test_rows = enriched
    gold_30_rows = [r for r in test_rows if r["family_id"] in gold_30_fams]
    gold_zero_rows = [r for r in test_rows if r["family_id"] in gold_zero_omission_fams]

    # A5 Same-Genre Distractor Intrusion Audit
    a5_rows = [r for r in test_rows if r["arm"] == "A5_obscured_length_matched" and isinstance(r.get("a5_distractor_intrusion"), dict)]
    def _a5_stats(sub: list[dict]) -> dict:
        if not sub:
            return {"n": 0, "intrusion_rate": None}
        flags = [1.0 if r["a5_distractor_intrusion"].get("has_intrusion") else 0.0 for r in sub]
        c4 = [int(_safe_float(r["a5_distractor_intrusion"].get("leaked_4gram_count")) or 0) for r in sub]
        r4 = [float(_safe_float(r["a5_distractor_intrusion"].get("leaked_4gram_rate")) or 0.0) for r in sub]
        sal = [int(_safe_float(r["a5_distractor_intrusion"].get("leaked_salient_count")) or 0) for r in sub]
        return {
            "n": len(sub),
            "n_with_intrusion": int(sum(flags)),
            "intrusion_rate": round(float(np.mean(flags)), 6),
            "mean_leaked_4gram_count": round(float(np.mean(c4)), 6),
            "max_leaked_4gram_count": int(max(c4)),
            "mean_leaked_4gram_rate": round(float(np.mean(r4)), 6),
            "mean_leaked_salient_count": round(float(np.mean(sal)), 6),
        }

    a5_intrusion_summary = {
        "overall_test": _a5_stats(a5_rows),
        "by_generator": {
            g: _a5_stats([r for r in a5_rows if r["generator"] == g])
            for g in sorted({r["generator"] for r in a5_rows})
        },
        "by_genre": {
            gn: _a5_stats([r for r in a5_rows if r["genre"] == gn])
            for gn in sorted({r["genre"] for r in a5_rows})
        },
    }

    held_out_summary = _summarize_stratum(test_rows, seed)
    gold_30_summary = _summarize_stratum(gold_30_rows, seed + 10000)
    gold_zero_summary = (
        _summarize_stratum(gold_zero_rows, seed + 20000)
        if gold_zero_rows
        else {
            "n_rows": 0,
            "n_families": 0,
            "status": "empty_zero_omission_stratum",
            "fallback_to_gold_audit_30": False,
            "generators": [],
            "by_arm": {},
            "by_generator_and_arm": {},
            "paired_contrasts_holm": {},
        }
    )

    # Per-generator H2a diagnostics (A4/A5 vs A0 & A2 relative overlap reduction; A4 - A2 Kendall's tau)
    per_gen_h2a: dict[str, dict] = {}
    bga = held_out_summary.get("by_generator_and_arm") or {}
    for g, arms_d in sorted(bga.items()):
        a0_ov = _safe_float(((arms_d.get("A0_ordinary_baseline") or {}).get("overlap_5gram") or {}).get("mean"))
        a2_ov = _safe_float(((arms_d.get("A2_visible_alternative") or {}).get("overlap_5gram") or {}).get("mean"))
        a4_ov = _safe_float(((arms_d.get("A4_obscured_alternative") or {}).get("overlap_5gram") or {}).get("mean"))
        a5_ov = _safe_float(((arms_d.get("A5_obscured_length_matched") or {}).get("overlap_5gram") or {}).get("mean"))
        a0_tau = _safe_float(((arms_d.get("A0_ordinary_baseline") or {}).get("kendall_tau_alternative") or {}).get("mean"))
        a2_tau = _safe_float(((arms_d.get("A2_visible_alternative") or {}).get("kendall_tau_alternative") or {}).get("mean"))
        a4_tau = _safe_float(((arms_d.get("A4_obscured_alternative") or {}).get("kendall_tau_alternative") or {}).get("mean"))
        per_gen_h2a[g] = {
            "a0_overlap_5gram": _round_opt(a0_ov),
            "a2_overlap_5gram": _round_opt(a2_ov),
            "a4_overlap_5gram": _round_opt(a4_ov),
            "a5_overlap_5gram": _round_opt(a5_ov),
            "rel_change_a4_vs_a0": _round_opt((a4_ov - a0_ov) / a0_ov) if (a0_ov and a4_ov is not None) else None,
            "rel_change_a5_vs_a0": _round_opt((a5_ov - a0_ov) / a0_ov) if (a0_ov and a5_ov is not None) else None,
            "rel_change_a4_vs_a2": _round_opt((a4_ov - a2_ov) / a2_ov) if (a2_ov and a4_ov is not None) else None,
            "rel_change_a5_vs_a2": _round_opt((a5_ov - a2_ov) / a2_ov) if (a2_ov and a5_ov is not None) else None,
            "delta_tau_a4_minus_a0": _round_opt(a4_tau - a0_tau) if (a4_tau is not None and a0_tau is not None) else None,
            "delta_tau_a4_minus_a2": _round_opt(a4_tau - a2_tau) if (a4_tau is not None and a2_tau is not None) else None,
            "passes_25pct_rel_a4_vs_a0": bool(a0_ov and a4_ov is not None and (a0_ov - a4_ov) / a0_ov >= 0.25),
            "passes_tau_025_a4_vs_a2": bool(a4_tau is not None and a2_tau is not None and (a4_tau - a2_tau) >= 0.25),
        }

    # Length-truncation diagnostic on test items (particularly A0 Mistral-7B)
    a0_test_rows = [r for r in test_rows if r["arm"] == "A0_ordinary_baseline"]
    a0_trunc = [r for r in a0_test_rows if r.get("finish_reason") == "length"]
    a0_trunc_blind_fail = 0
    for r in a0_trunc:
        j = r.get("judge")
        if j is not None:
            b_ok = (
                j.get("output_support") == 1
                and float(j.get("required_source_coverage", 0.0)) >= 1.0 - 1e-9
                and j.get("modality_preservation") == 1
            )
            if not b_ok:
                a0_trunc_blind_fail += 1
    a0_trunc_summary = {
        "n_a0_test": len(a0_test_rows),
        "n_a0_length_truncated": len(a0_trunc),
        "n_a0_length_truncated_blind_unfaithful": a0_trunc_blind_fail,
        "by_generator": dict(sorted(Counter(r["generator"] for r in a0_trunc).items())),
        "by_genre": dict(sorted(Counter(r["genre"] for r in a0_trunc).items())),
        "n_a1_to_a5_length_truncated": sum(
            1 for r in test_rows if r["arm"] != "A0_ordinary_baseline" and r.get("finish_reason") == "length"
        ),
    }

    # Judge sensitivity excluding OLMo-2-32B on A0 vs A4
    no_olmo_records = [rec for rec in judge_records if rec.get("judge") != "olmo2_32b"]
    no_olmo_agg = _aggregate_item_judgments(no_olmo_records, key_field="orig_id")
    no_olmo_sens: dict[str, dict] = {}
    for arm_k in ("A0_ordinary_baseline", "A4_obscured_alternative"):
        arows = [r for r in test_rows if r["arm"] == arm_k and r["id"] in no_olmo_agg]
        if arows:
            no_olmo_sens[arm_k] = {
                "n_items": len(arows),
                "blind_output_support": round(float(np.mean([no_olmo_agg[r["id"]]["output_support"] for r in arows])), 6),
                "blind_required_source_coverage": round(float(np.mean([no_olmo_agg[r["id"]]["required_source_coverage"] for r in arows])), 6),
                "blind_prose_naturalness": round(float(np.mean([no_olmo_agg[r["id"]]["prose_naturalness"] for r in arows])), 6),
            }

    out = {
        "schema_version": "1.1",
        "track": "H2",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "bootstrap_draws": draws,
        "dataset_summary": {
            "n_total_graded_rows": len(enriched),
            "n_held_out_test_rows": len(test_rows),
            "n_held_out_test_families": len({r["family_id"] for r in test_rows}),
            "n_gold_audit_30_families": len({r["family_id"] for r in gold_30_rows}),
            "n_gold_complete_zero_omission_families": len({r["family_id"] for r in gold_zero_rows}),
            "w3_audit_receipt_present": audit_receipt_present,
            "n_judge_records_loaded": len(judge_records),
        },
        "cross_family_judge_reliability": _compute_judge_reliability(judge_records),
        "sentinel_validation": _compute_sentinel_stats(judge_records),
        "a5_distractor_intrusion": a5_intrusion_summary,
        "per_generator_h2a_diagnostics": per_gen_h2a,
        "a0_length_truncation_audit": a0_trunc_summary,
        "judge_sensitivity_excluding_olmo2_32b": no_olmo_sens,
        "held_out_test_all_80": held_out_summary,
        "gold_audit_30_stratum": gold_30_summary,
        "gold_complete_zero_omission_stratum": gold_zero_summary,
    }
    _write_json(out_dir / "h2_factorial_metrics.json", out)
    return out


# ---------------------------------------------------------------------------
# Track H3: Trajectory Geometry, Segmentation Ablation, H3b Partial Corr & H3c OOD
# ---------------------------------------------------------------------------

def _extract_doc_vector(doc: dict, feature_set: str, encoder: str | None = None, encoders_multi: tuple[str, ...] = H3_PRIMARY_ENCODERS) -> list[float]:
    """Extract deterministic pure-numeric feature vector for B0, B1, B2, B0+B1, B0+B1+B2, B3, B4."""
    b0_map = doc.get("b0") or {}
    enc_map = doc.get("encoders") or {}

    def _b0() -> list[float]:
        return [float(b0_map[k]) if _safe_float(b0_map.get(k)) is not None else float("nan") for k in H3_B0_KEYS]

    def _b1(ek: str) -> list[float]:
        cl = (enc_map.get(ek) or {}).get("cloud") or {}
        vals = []
        for m in H3_CLOUD_METRICS:
            entry = cl.get(m) or {}
            for sub in ("raw", "z"):
                v = _safe_float(entry.get(sub))
                vals.append(v if v is not None else float("nan"))
        return vals

    def _b2(ek: str) -> list[float]:
        tr = (enc_map.get(ek) or {}).get("trajectory") or {}
        vals = []
        for m in H3_TRAJ_METRICS:
            entry = tr.get(m) or {}
            for sub in ("raw", "z"):
                v = _safe_float(entry.get(sub))
                vals.append(v if v is not None else float("nan"))
        return vals

    def _b3_multi() -> list[float]:
        # Cross-encoder mean + dispersion across primary encoders for key cloud & trajectory Z/raw stats
        avail = [e for e in encoders_multi if e in enc_map]
        if not avail:
            return []
        feats: list[float] = []
        for grp, metrics in (("cloud", H3_CLOUD_METRICS), ("trajectory", H3_TRAJ_METRICS)):
            for m in metrics:
                for sub in ("raw", "z"):
                    vs = [_safe_float((((enc_map.get(e) or {}).get(grp) or {}).get(m) or {}).get(sub)) for e in avail]
                    vs_clean = [x for x in vs if x is not None]
                    if vs_clean:
                        feats.append(float(np.mean(vs_clean)))
                        feats.append(float(np.std(vs_clean)))
                    else:
                        feats.extend([float("nan"), float("nan")])
        return feats

    if feature_set == "B0":
        return _b0()
    if feature_set == "B1":
        assert encoder is not None
        return _b1(encoder)
    if feature_set == "B2":
        assert encoder is not None
        return _b2(encoder)
    if feature_set == "B0+B1":
        assert encoder is not None
        return _b0() + _b1(encoder)
    if feature_set == "B0+B1+B2":
        assert encoder is not None
        return _b0() + _b1(encoder) + _b2(encoder)
    if feature_set == "B3":
        return _b3_multi()
    if feature_set == "B4":
        avail = [e for e in encoders_multi if e in enc_map]
        vec = _b0()
        for e in avail:
            vec.extend(_b1(e))
            vec.extend(_b2(e))
        vec.extend(_b3_multi())
        return vec
    raise ValueError(f"Unknown feature_set: {feature_set}")


def _load_h3_feature_shards(w6_dir: Path, patterns: tuple[str, ...]) -> list[dict]:
    """Load single or sharded H3 feature JSONL(.gz) files, merging encoder dicts per doc_id."""
    files: list[Path] = []
    seen_paths: set[Path] = set()
    for pat in patterns:
        for fp in _glob_jsonl(w6_dir, pat):
            if fp not in seen_paths:
                seen_paths.add(fp)
                files.append(fp)
    if not files:
        return []
    merged_by_id: dict[str, dict] = {}
    for fp in files:
        for row in _read_jsonl(fp):
            did = str(row["doc_id"])
            if did not in merged_by_id:
                rec = dict(row)
                rec["encoders"] = dict(row.get("encoders") or {})
                merged_by_id[did] = rec
            else:
                prev = merged_by_id[did]
                for ek, ev in (row.get("encoders") or {}).items():
                    prev["encoders"][ek] = ev
                if not prev.get("b0") and row.get("b0"):
                    prev["b0"] = row["b0"]
    return [merged_by_id[k] for k in sorted(merged_by_id.keys())]


def _load_h3_summary_shards(w6_dir: Path, stem_prefix: str) -> dict:
    """Load and merge single or sharded H3 summary JSON files."""
    if not w6_dir.is_dir():
        return {}
    merged: dict[str, Any] = {
        "segmentation_ablation": {},
        "reencoded_contextual_permutation": {},
        "cross_encoder_alignment": {},
    }
    for sp in sorted(w6_dir.glob(f"{stem_prefix}*.json")):
        if not sp.is_file():
            continue
        data = json.loads(sp.read_text(encoding="utf-8"))
        for k in ("segmentation_ablation", "reencoded_contextual_permutation", "cross_encoder_alignment"):
            if isinstance(data.get(k), dict):
                merged[k].update(data[k])
    return merged


def analyze_h3(work_dir: Path, out_dir: Path, draws: int = 5000, seed: int = SEED) -> dict | None:
    w6_dir = work_dir / "w6"
    raid_docs = _load_h3_feature_shards(w6_dir, ("h3_raid_features*.jsonl",))
    if not raid_docs:
        return None

    raid_summary = _load_h3_summary_shards(w6_dir, "h3_raid_summary")
    avail_encoders = [
        e for e in H3_ALL_ENCODERS
        if any(e in (d.get("encoders") or {}) for d in raid_docs)
    ]
    primary_avail = tuple(e for e in H3_PRIMARY_ENCODERS if e in avail_encoders)

    # ------------------------------------------------------------------
    # H3a: Intact vs Sentence-Permuted Coherence AUROC (Train-only fit!)
    # ------------------------------------------------------------------
    perm_docs = [d for d in raid_docs if d.get("is_permuted_control")]
    perm_parent_ids = {str(d["doc_id"]).replace("__permuted", "") for d in perm_docs}
    intact_matched = [d for d in raid_docs if (not d.get("is_permuted_control")) and str(d["doc_id"]) in perm_parent_ids]
    coh_docs = intact_matched + perm_docs

    # Strictly disjoint source_id + domain split (id_train -> train; ood_test -> test; fallback hash split if needed)
    coh_train = [d for d in coh_docs if d.get("ood_domain_split") in ("id_train", "dev")]
    coh_test = [d for d in coh_docs if d.get("ood_domain_split") in ("ood_test", "test")]
    if len(coh_train) < 20 or len(coh_test) < 20:
        # Fallback: strict source_id hash 70/30 split
        coh_train, coh_test = [], []
        for d in coh_docs:
            h = int.from_bytes(hashlib.sha256(f"{seed}:h3a:{d['source_id']}".encode()).digest()[:8], "big") / 2**64
            (coh_train if h < 0.70 else coh_test).append(d)

    y_coh_tr = np.array([0 if d.get("is_permuted_control") else 1 for d in coh_train], dtype=np.int64)
    y_coh_te = np.array([0 if d.get("is_permuted_control") else 1 for d in coh_test], dtype=np.int64)
    f_coh_tr = [str(d["source_id"]) for d in coh_train]
    f_coh_te = [str(d["source_id"]) for d in coh_test]

    h3a_per_encoder: dict[str, dict] = {}
    h3a_b2_vs_b0b1_tests: dict[str, dict] = {}
    h3a_full_vs_b0b1_tests: dict[str, dict] = {}

    if len(coh_train) >= 10 and len(coh_test) >= 10 and len(np.unique(y_coh_tr)) == 2 and len(np.unique(y_coh_te)) == 2:
        X_b0_tr = np.array([_extract_doc_vector(d, "B0") for d in coh_train], dtype=np.float64)
        X_b0_te = np.array([_extract_doc_vector(d, "B0") for d in coh_test], dtype=np.float64)
        p_b0_te, lam_b0 = _fit_predict_logistic_cv(X_b0_tr, y_coh_tr, f_coh_tr, X_b0_te, seed=seed)
        b0_res = {**_single_auroc_family_bootstrap(p_b0_te, y_coh_te, f_coh_te, draws=draws, seed=seed), "best_lambda": lam_b0}

        for e_i, enc in enumerate(avail_encoders):
            probes = {"B0": b0_res}
            preds_map = {"B0": p_b0_te}
            for fset in ("B1", "B0+B1", "B2", "B0+B1+B2"):
                Xtr = np.array([_extract_doc_vector(d, fset, encoder=enc) for d in coh_train], dtype=np.float64)
                Xte = np.array([_extract_doc_vector(d, fset, encoder=enc) for d in coh_test], dtype=np.float64)
                pte, blam = _fit_predict_logistic_cv(Xtr, y_coh_tr, f_coh_tr, Xte, seed=seed + e_i * 10 + 1)
                preds_map[fset] = pte
                probes[fset] = {
                    **_single_auroc_family_bootstrap(pte, y_coh_te, f_coh_te, draws=draws, seed=seed + e_i * 10 + 2),
                    "best_lambda": blam,
                }
            h3a_per_encoder[enc] = probes
            t_b2 = _paired_auroc_family_bootstrap(preds_map["B0+B1"], preds_map["B2"], y_coh_te, f_coh_te, draws=draws, seed=seed + 300 + e_i)
            t_full = _paired_auroc_family_bootstrap(preds_map["B0+B1"], preds_map["B0+B1+B2"], y_coh_te, f_coh_te, draws=draws, seed=seed + 400 + e_i)
            if t_b2 is not None:
                h3a_b2_vs_b0b1_tests[enc] = t_b2
            if t_full is not None:
                h3a_full_vs_b0b1_tests[enc] = t_full

        # Multi-encoder B3 & B4
        if len(primary_avail) >= 2:
            for fset in ("B3", "B4"):
                Xtr = np.array([_extract_doc_vector(d, fset, encoders_multi=primary_avail) for d in coh_train], dtype=np.float64)
                Xte = np.array([_extract_doc_vector(d, fset, encoders_multi=primary_avail) for d in coh_test], dtype=np.float64)
                pte, blam = _fit_predict_logistic_cv(Xtr, y_coh_tr, f_coh_tr, Xte, seed=seed + 555)
                h3a_per_encoder.setdefault("multi_encoder", {})[fset] = {
                    **_single_auroc_family_bootstrap(pte, y_coh_te, f_coh_te, draws=draws, seed=seed + 556),
                    "best_lambda": blam,
                }

        _apply_holm_to_dict(h3a_b2_vs_b0b1_tests)
        _apply_holm_to_dict(h3a_full_vs_b0b1_tests)

    # Corpus spherical-Gaussian null Z-score summary (B1 cloud) & permutation Z-score summary (B2 trajectory)
    null_z_summary: dict[str, dict] = {}
    for enc in avail_encoders:
        cloud_z_intact = {m: [] for m in H3_CLOUD_METRICS}
        traj_z_intact = {m: [] for m in H3_TRAJ_METRICS}
        traj_z_perm = {m: [] for m in H3_TRAJ_METRICS}
        for d in coh_docs:
            em = (d.get("encoders") or {}).get(enc) or {}
            if not d.get("is_permuted_control"):
                for m in H3_CLOUD_METRICS:
                    v = _safe_float(((em.get("cloud") or {}).get(m) or {}).get("z"))
                    if v is not None:
                        cloud_z_intact[m].append(v)
                for m in H3_TRAJ_METRICS:
                    v = _safe_float(((em.get("trajectory") or {}).get(m) or {}).get("z"))
                    if v is not None:
                        traj_z_intact[m].append(v)
            else:
                for m in H3_TRAJ_METRICS:
                    v = _safe_float(((em.get("trajectory") or {}).get(m) or {}).get("z"))
                    if v is not None:
                        traj_z_perm[m].append(v)
        null_z_summary[enc] = {
            "cloud_spherical_gaussian_z_intact": {
                m: {"n": len(vs), "mean": round(float(np.mean(vs)), 5), "std": round(float(np.std(vs)), 5)} if vs else {"n": 0, "mean": None, "std": None}
                for m, vs in cloud_z_intact.items()
            },
            "trajectory_permutation_z_intact": {
                m: {"n": len(vs), "mean": round(float(np.mean(vs)), 5), "std": round(float(np.std(vs)), 5)} if vs else {"n": 0, "mean": None, "std": None}
                for m, vs in traj_z_intact.items()
            },
            "trajectory_permutation_z_permuted": {
                m: {"n": len(vs), "mean": round(float(np.mean(vs)), 5), "std": round(float(np.std(vs)), 5)} if vs else {"n": 0, "mean": None, "std": None}
                for m, vs in traj_z_perm.items()
            },
        }

    # Pre-registered Gate 4: B2 - (B0+B1) >= +0.03 AUROC and Holm-significant on >= 3/4 primary encoders
    n_prim_pass = sum(
        1 for e in primary_avail
        if (h3a_b2_vs_b0b1_tests.get(e) or {}).get("holm_rejected_005")
        and float((h3a_b2_vs_b0b1_tests.get(e) or {}).get("delta_auroc", 0.0)) >= 0.03
    )
    h3a_passed = bool(primary_avail and n_prim_pass >= math.ceil(0.75 * len(primary_avail)))
    h3a_b2_ge_080_all_primary = bool(
        primary_avail
        and all(
            float(((h3a_per_encoder.get(e) or {}).get("B2") or {}).get("auroc") or 0.0) >= 0.80
            for e in primary_avail
        )
    )
    n_coh_id_dev_unused = sum(1 for d in coh_docs if d.get("ood_domain_split") == "id_dev")

    # ------------------------------------------------------------------
    # H3b: Cross-Encoder Alignment + Partial Correlation with Blinded Naturalness & Fidelity
    # ------------------------------------------------------------------
    cross_enc_raw = raid_summary.get("cross_encoder_alignment") or {}
    # Build symmetric matrices for plotting and clean reporting
    cka_matrix = {e: {e2: (1.0 if e == e2 else None) for e2 in avail_encoders} for e in avail_encoders}
    rdm_matrix = {e: {e2: (1.0 if e == e2 else None) for e2 in avail_encoders} for e in avail_encoders}
    proc_matrix = {e: {e2: (0.0 if e == e2 else None) for e2 in avail_encoders} for e in avail_encoders}
    for pair_key, vals in cross_enc_raw.items():
        if "__vs__" not in pair_key:
            continue
        ea, eb = pair_key.split("__vs__", 1)
        if ea in cka_matrix and eb in cka_matrix[ea]:
            cka_matrix[ea][eb] = cka_matrix[eb][ea] = vals.get("median_cka")
            rdm_matrix[ea][eb] = rdm_matrix[eb][ea] = vals.get("median_rdm_pearson")
            proc_res = (vals.get("cross_fitted_procrustes") or {}).get("mean_l2_residual")
            proc_matrix[ea][eb] = proc_matrix[eb][ea] = _round_opt(proc_res)

    h3b_partial_corrs: dict[str, dict] = {}
    h3b_ridge_probes: dict[str, dict] = {}
    h2_panel_docs = _load_h3_feature_shards(w6_dir, ("h3_h2_panel_features*.jsonl", "h3_h2_features*.jsonl"))
    if h2_panel_docs:
        # Load H2 graded (sharded or merged; fallback to w4_gen) + judge ratings to join on h2_rev__<id>
        graded_by_id: dict[str, dict] = {}
        w46_files = _glob_jsonl(work_dir / "w4_6", "w4_6_h2_graded*.jsonl")
        if w46_files:
            for fp in w46_files:
                for r in _read_jsonl(fp):
                    graded_by_id[str(r["id"])] = r
        else:
            for fp in _glob_jsonl(work_dir / "w4", "w4_gen_*.jsonl"):
                for r in _read_jsonl(fp):
                    graded_by_id[str(r["id"])] = r
        h2_judges, _ = _load_w5_judgments(work_dir, "h2")
        h2_judge_agg = _aggregate_item_judgments(h2_judges, key_field="orig_id")
        h2_judge_by_tuple: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
        for rec in h2_judges:
            if not rec.get("is_sentinel") and rec.get("ok") and rec.get("arm") and rec.get("generator"):
                h2_judge_by_tuple[(str(rec["family_id"]), str(rec["generator"]), str(rec["arm"]))].append(rec)

        joined: list[dict] = []
        for d in h2_panel_docs:
            did = str(d["doc_id"])
            if not did.startswith("h2_rev__"):
                continue
            gid = did[len("h2_rev__"):]
            gr = graded_by_id.get(gid)
            jg = h2_judge_agg.get(gid)
            if jg is None and gr is not None:
                tup_recs = h2_judge_by_tuple.get((str(gr["family_id"]), str(gr["generator"]), str(gr["arm"])))
                if tup_recs:
                    jg = _aggregate_item_judgments(tup_recs, key_field="family_id").get(str(gr["family_id"]))
            if gr is None and jg is None:
                continue
            joined.append({
                "doc": d,
                "family_id": str(d.get("source_id") or (gr or {}).get("family_id")),
                "genre": str(d.get("domain") or (gr or {}).get("genre") or "unknown"),
                "split": str(d.get("ood_domain_split") or (gr or {}).get("split") or "test"),
                "n_words": _safe_float((d.get("b0") or {}).get("n_words")),
                "overlap_5gram": _safe_float((gr or {}).get("overlap_5gram")),
                "redraft_verify_v2_wf_score": _safe_float((gr or {}).get("redraft_verify_v2_wf_score")),
                "prose_naturalness": _safe_float((jg or {}).get("prose_naturalness")),
                "discourse_coherence": _safe_float((jg or {}).get("discourse_coherence")),
                "output_support": _safe_float((jg or {}).get("output_support_mean")),
            })

        if len(joined) >= 15:
            # Build covariate matrix: [n_words, overlap_5gram, genre one-hot (drop first)]
            genres_sorted = sorted({j["genre"] for j in joined})
            cov_rows = []
            for j in joined:
                nw = j["n_words"] if j["n_words"] is not None else float("nan")
                ov = j["overlap_5gram"] if j["overlap_5gram"] is not None else 0.0
                g_oh = [1.0 if j["genre"] == g else 0.0 for g in genres_sorted[1:]]
                cov_rows.append([nw, ov, *g_oh])
            Z_cov = np.array(cov_rows, dtype=np.float64)
            j_fams = [j["family_id"] for j in joined]

            geom_specs = (
                ("turn_radians_raw", "trajectory", "turn_radians_mean", "raw"),
                ("turn_radians_z", "trajectory", "turn_radians_mean", "z"),
                ("lag1_cosine_raw", "trajectory", "lag1_cosine_mean", "raw"),
                ("lag1_cosine_z", "trajectory", "lag1_cosine_mean", "z"),
                ("progression_ratio_raw", "trajectory", "progression_ratio", "raw"),
                ("effective_rank_raw", "cloud", "centered_effective_rank", "raw"),
                ("effective_rank_z", "cloud", "centered_effective_rank", "z"),
                ("mst_h0_raw", "cloud", "mst_h0_cosine_length", "raw"),
            )
            targets = ("prose_naturalness", "discourse_coherence", "output_support", "redraft_verify_v2_wf_score")

            for e_i, enc in enumerate(avail_encoders):
                enc_corrs: dict[str, dict] = {}
                for t_i, tgt in enumerate(targets):
                    y_arr = np.array([j[tgt] if j[tgt] is not None else float("nan") for j in joined], dtype=np.float64)
                    if int(np.isfinite(y_arr).sum()) < 15:
                        continue
                    t_map = {}
                    for g_i, (glabel, grp, mkey, subk) in enumerate(geom_specs):
                        raw_xs = [
                            _safe_float(((((j["doc"].get("encoders") or {}).get(enc) or {}).get(grp) or {}).get(mkey) or {}).get(subk))
                            for j in joined
                        ]
                        x_arr = np.array([v if v is not None else float("nan") for v in raw_xs], dtype=np.float64)
                        pc = _partial_corr_family_bootstrap(
                            x_arr, y_arr, Z_cov, j_fams, draws=draws, seed=seed + 700 + e_i * 100 + t_i * 20 + g_i
                        )
                        if pc is not None:
                            t_map[glabel] = pc
                    if t_map:
                        _apply_holm_to_dict(t_map)
                        enc_corrs[tgt] = t_map
                if enc_corrs:
                    h3b_partial_corrs[enc] = enc_corrs

            # Train-only Ridge probes predicting prose_naturalness & discourse_coherence on Held-Out Test families
            j_tr = [j for j in joined if j["split"] in ("dev", "id_train")]
            j_te = [j for j in joined if j["split"] in ("test", "ood_test")]
            if len(j_tr) >= 10 and len(j_te) >= 10:
                for tgt in ("prose_naturalness", "discourse_coherence"):
                    tr_sub = [j for j in j_tr if j[tgt] is not None]
                    te_sub = [j for j in j_te if j[tgt] is not None]
                    if len(tr_sub) < 10 or len(te_sub) < 10:
                        continue
                    ytr = np.array([j[tgt] for j in tr_sub], dtype=np.float64)
                    yte = np.array([j[tgt] for j in te_sub], dtype=np.float64)
                    ftr = [j["family_id"] for j in tr_sub]
                    tgt_res = {}
                    multi_encs = primary_avail if primary_avail else tuple(avail_encoders)
                    for fset in ("B0", "B4"):
                        Xtr = np.array([_extract_doc_vector(j["doc"], fset, encoders_multi=multi_encs) for j in tr_sub], dtype=np.float64)
                        Xte = np.array([_extract_doc_vector(j["doc"], fset, encoders_multi=multi_encs) for j in te_sub], dtype=np.float64)
                        preds, blam = _fit_predict_ridge_cv(Xtr, ytr, ftr, Xte, seed=seed + 888)
                        r_val, rho_val = _pearson_and_spearman(preds, yte)
                        ss_res = float(np.sum((yte - preds) ** 2))
                        ss_tot = float(np.sum((yte - yte.mean()) ** 2))
                        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else None
                        tgt_res[fset] = {"pearson_r": _round_opt(r_val), "spearman_rho": _round_opt(rho_val), "r2": _round_opt(r2), "best_lambda": blam}
                    h3b_ridge_probes[tgt] = tgt_res

    # ------------------------------------------------------------------
    # H3c: RAID GTCL Pooled Random 80/20 vs Strictly source_id + Domain-Held-Out OOD Split
    # ------------------------------------------------------------------
    intact_raid = [d for d in raid_docs if (not d.get("is_permuted_control")) and d.get("label_ai") in (0, 1)]
    rand_tr = [d for d in intact_raid if d.get("gtcl_random_split") == "train"]
    rand_te = [d for d in intact_raid if d.get("gtcl_random_split") == "test"]
    ood_tr = [d for d in intact_raid if d.get("ood_domain_split") == "id_train"]
    ood_te = [d for d in intact_raid if d.get("ood_domain_split") == "ood_test"]

    rand_tr_sids = {str(d["source_id"]) for d in rand_tr}
    rand_te_sids = {str(d["source_id"]) for d in rand_te}
    ood_tr_sids = {str(d["source_id"]) for d in ood_tr}
    ood_te_sids = {str(d["source_id"]) for d in ood_te}
    rand_leak_frac = len(rand_tr_sids & rand_te_sids) / max(1, len(rand_te_sids))
    ood_leak_frac = len(ood_tr_sids & ood_te_sids) / max(1, len(ood_te_sids))

    def _run_h3c_regime(tr_docs: list[dict], te_docs: list[dict], reg_seed: int) -> dict:
        if len(tr_docs) < 10 or len(te_docs) < 10:
            return {}
        ytr = np.array([int(d["label_ai"]) for d in tr_docs], dtype=np.int64)
        yte = np.array([int(d["label_ai"]) for d in te_docs], dtype=np.int64)
        if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
            return {}
        ftr = [str(d["source_id"]) for d in tr_docs]
        fte = [str(d["source_id"]) for d in te_docs]
        var_te = [str(d.get("variant", "")) for d in te_docs]

        res: dict[str, Any] = {"by_encoder": {}, "multi_encoder": {}}
        # B0 shared
        Xb0_tr = np.array([_extract_doc_vector(d, "B0") for d in tr_docs], dtype=np.float64)
        Xb0_te = np.array([_extract_doc_vector(d, "B0") for d in te_docs], dtype=np.float64)
        pb0, lam_b0 = _fit_predict_logistic_cv(Xb0_tr, ytr, ftr, Xb0_te, seed=reg_seed)

        def _pack_eval(probs: np.ndarray, lam: float, s_off: int) -> dict:
            ov = _single_auroc_family_bootstrap(probs, yte, fte, draws=draws, seed=s_off)
            raw_m = np.array([v in ("human", "ai_raw") for v in var_te], dtype=bool)
            par_m = np.array([v in ("human", "ai_paraphrase") for v in var_te], dtype=bool)
            return {
                **ov,
                "auroc_human_vs_ai_raw": _round_opt(_auroc_fast(probs[raw_m], yte[raw_m])) if np.any(raw_m) else None,
                "auroc_human_vs_ai_paraphrase": _round_opt(_auroc_fast(probs[par_m], yte[par_m])) if np.any(par_m) else None,
                "best_lambda": lam,
            }

        b0_packed = _pack_eval(pb0, lam_b0, reg_seed + 1)
        res["B0"] = b0_packed

        for e_i, enc in enumerate(avail_encoders):
            enc_out = {"B0": b0_packed}
            preds_e = {"B0": pb0}
            for f_i, fset in enumerate(("B1", "B0+B1", "B2", "B0+B1+B2")):
                Xtr = np.array([_extract_doc_vector(d, fset, encoder=enc) for d in tr_docs], dtype=np.float64)
                Xte = np.array([_extract_doc_vector(d, fset, encoder=enc) for d in te_docs], dtype=np.float64)
                pte, lam = _fit_predict_logistic_cv(Xtr, ytr, ftr, Xte, seed=reg_seed + 20 + e_i * 10 + f_i)
                preds_e[fset] = pte
                enc_out[fset] = _pack_eval(pte, lam, reg_seed + 100 + e_i * 10 + f_i)
            enc_out["delta_B2_vs_B0B1"] = _paired_auroc_family_bootstrap(
                preds_e["B0+B1"], preds_e["B2"], yte, fte, draws=draws, seed=reg_seed + 300 + e_i
            )
            enc_out["delta_B0B1B2_vs_B0B1"] = _paired_auroc_family_bootstrap(
                preds_e["B0+B1"], preds_e["B0+B1+B2"], yte, fte, draws=draws, seed=reg_seed + 350 + e_i
            )
            res["by_encoder"][enc] = enc_out

        if len(primary_avail) >= 2:
            for f_i, fset in enumerate(("B3", "B4")):
                Xtr = np.array([_extract_doc_vector(d, fset, encoders_multi=primary_avail) for d in tr_docs], dtype=np.float64)
                Xte = np.array([_extract_doc_vector(d, fset, encoders_multi=primary_avail) for d in te_docs], dtype=np.float64)
                pte, lam = _fit_predict_logistic_cv(Xtr, ytr, ftr, Xte, seed=reg_seed + 500 + f_i)
                res["multi_encoder"][fset] = _pack_eval(pte, lam, reg_seed + 520 + f_i)
        return res

    h3c_random = _run_h3c_regime(rand_tr, rand_te, seed + 1000)
    h3c_ood = _run_h3c_regime(ood_tr, ood_te, seed + 2000)

    # Summarize exact OOD collapse (`ood_auroc - random_auroc`) for B0, B0+B1, B2, B4
    ood_collapse = {}
    if h3c_random and h3c_ood:
        if "B0" in h3c_random and "B0" in h3c_ood:
            ra, oa = h3c_random["B0"]["auroc"], h3c_ood["B0"]["auroc"]
            ood_collapse["B0"] = {
                "random_auroc": ra,
                "ood_auroc": oa,
                "delta_ood_minus_random": round(oa - ra, 6) if (ra is not None and oa is not None) else None,
            }
        for enc in avail_encoders:
            if enc in h3c_random.get("by_encoder", {}) and enc in h3c_ood.get("by_encoder", {}):
                for fset in ("B0+B1", "B2", "B0+B1+B2"):
                    ra = h3c_random["by_encoder"][enc][fset]["auroc"]
                    oa = h3c_ood["by_encoder"][enc][fset]["auroc"]
                    ood_collapse[f"{enc}__{fset}"] = {
                        "random_auroc": ra,
                        "ood_auroc": oa,
                        "delta_ood_minus_random": round(oa - ra, 6) if (ra is not None and oa is not None) else None,
                    }
        for fset in ("B3", "B4"):
            if fset in h3c_random.get("multi_encoder", {}) and fset in h3c_ood.get("multi_encoder", {}):
                ra = h3c_random["multi_encoder"][fset]["auroc"]
                oa = h3c_ood["multi_encoder"][fset]["auroc"]
                ood_collapse[f"multi_encoder__{fset}"] = {
                    "random_auroc": ra,
                    "ood_auroc": oa,
                    "delta_ood_minus_random": round(oa - ra, 6) if (ra is not None and oa is not None) else None,
                }

    # Audit exact RAID AI generator composition across splits (explicitly tracking single-generator deviation)
    raid_gen_counts = dict(sorted(Counter(
        str(d.get("generator_model") or "unknown")
        for d in intact_raid
        if int(d.get("label_ai", 0)) == 1
    ).items()))
    raid_gen_by_split: dict[str, dict[str, int]] = {}
    for sp in ("id_train", "id_dev", "ood_test"):
        sp_cnt = dict(sorted(Counter(
            str(d.get("generator_model") or "unknown")
            for d in intact_raid
            if int(d.get("label_ai", 0)) == 1 and d.get("ood_domain_split") == sp
        ).items()))
        if sp_cnt:
            raid_gen_by_split[sp] = sp_cnt
    tr_ai_gens = set(raid_gen_by_split.get("id_train", {}).keys())
    te_ai_gens = set(raid_gen_by_split.get("ood_test", {}).keys())
    generator_ood_tested = bool(te_ai_gens and (te_ai_gens - tr_ai_gens))
    if len(raid_gen_counts) == 1:
        sole_gen = next(iter(raid_gen_counts.keys())).replace("-", "_")
        ood_scope = f"source_id_and_domain_only_single_generator_{sole_gen}"
    elif generator_ood_tested:
        ood_scope = "source_id_domain_and_generator_ood"
    else:
        ood_scope = "source_id_and_domain_only_shared_generators"

    out = {
        "schema_version": "1.1",
        "track": "H3",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "bootstrap_draws": draws,
        "encoders_available": avail_encoders,
        "dataset_summary": {
            "n_raid_docs_total": len(raid_docs),
            "n_raid_intact_docs": len(intact_raid),
            "n_raid_permuted_controls": len(perm_docs),
            "raid_generator_models": raid_gen_counts,
            "raid_generator_models_by_split": raid_gen_by_split,
            "generator_ood_tested": generator_ood_tested,
            "ood_scope": ood_scope,
            "permutation_draws_note": "100 within-document permutation draws on the 1,200-doc segmentation subset; 50 draws on the remaining 1,800 RAID docs and H2 revision panel.",
        },
        "h3a_coherence": {
            "n_train_docs": len(coh_train),
            "n_test_docs": len(coh_test),
            "n_id_dev_unused_docs": n_coh_id_dev_unused,
            "n_test_source_families": len(set(f_coh_te)),
            "h3a_passed": h3a_passed,
            "h3a_b2_ge_080_all_primary": h3a_b2_ge_080_all_primary,
            "h3a_verdict": (
                "confirmed"
                if (h3a_passed and h3a_b2_ge_080_all_primary)
                else ("partially_confirmed_gate4_passed_b2_below_080" if h3a_passed else "falsified")
            ),
            "h3a_gate4_rule": "B2 - (B0+B1) >= +0.03 AUROC and Holm p <= 0.05 on >= 3/4 primary encoders",
            "probes_by_encoder": h3a_per_encoder,
            "b2_vs_b0b1_paired_bootstrap_holm": h3a_b2_vs_b0b1_tests,
            "b0b1b2_vs_b0b1_paired_bootstrap_holm": h3a_full_vs_b0b1_tests,
            "segmentation_4regime_ablation": raid_summary.get("segmentation_ablation") or {},
            "frozen_vs_reencoded_contextual_permutation": raid_summary.get("reencoded_contextual_permutation") or {},
            "matched_null_z_summary": null_z_summary,
        },
        "h3b_cross_encoder_and_prose": {
            "cross_encoder_alignment_pairs": cross_enc_raw,
            "cka_matrix": cka_matrix,
            "rdm_pearson_matrix": rdm_matrix,
            "procrustes_l2_residual_matrix": proc_matrix,
            "partial_correlations_controlling_length_genre_5gram": h3b_partial_corrs,
            "ridge_probes_blind_prose": h3b_ridge_probes,
        },
        "h3c_gtcl_random_vs_ood": {
            "random_split_summary": {
                "n_train": len(rand_tr),
                "n_test": len(rand_te),
                "source_id_leakage_fraction": round(rand_leak_frac, 6),
            },
            "ood_domain_split_summary": {
                "n_train": len(ood_tr),
                "n_test": len(ood_te),
                "ood_test_domains": sorted({str(d.get("domain")) for d in ood_te}),
                "source_id_leakage_fraction": round(ood_leak_frac, 6),
            },
            "gtcl_pooled_random_80_20": h3c_random,
            "strict_source_id_domain_ood": h3c_ood,
            "ood_auroc_collapse_summary": ood_collapse,
        },
    }
    _write_json(out_dir / "h3_trajectory_geometry.json", out)
    return out


# ---------------------------------------------------------------------------
# Track H4: Matched-Budget Selection Policy Ablation (S0, S1, S1b, S2, S3)
# ---------------------------------------------------------------------------

def analyze_h4(work_dir: Path, out_dir: Path, draws: int = 5000, seed: int = SEED) -> dict | None:
    sel_files = _glob_jsonl(work_dir / "w7", "w7_3_selected_policies*.jsonl")
    if not sel_files:
        return None
    sel_by_key: dict[tuple[str, str, str], dict] = {}
    for fp in sel_files:
        for r in _read_jsonl(fp):
            sel_by_key[(str(r["policy"]), str(r["family_id"]), str(r["generator"]))] = r
    selected = [sel_by_key[k] for k in sorted(sel_by_key.keys())]
    if not selected:
        return None

    h4_fams = sorted({r["family_id"] for r in selected})
    h4_gens = sorted({r["generator"] for r in selected})
    h4_fam_set, h4_gen_set = set(h4_fams), set(h4_gens)

    # Load all W7 candidates (sharded or merged) for token accounting
    cand_by_id: dict[str, dict] = {}
    for fp in _glob_jsonl(work_dir / "w7", "w7_3_all_candidates_scored*.jsonl"):
        for r in _read_jsonl(fp):
            cand_by_id[str(r["id"])] = r
    all_cands = [cand_by_id[k] for k in sorted(cand_by_id.keys())]

    # Load ledgers for extractor token accounting
    ledgers_path = _resolve_jsonl(work_dir / "w3" / "h2_ledgers_merged_120.jsonl")
    ledgers_by_fam = {r["family_id"]: r for r in _read_jsonl(ledgers_path)} if ledgers_path is not None else {}

    # Load greedy S0 from W4_6 graded (sharded or merged; or W4 gen fallback)
    s0_map: dict[tuple[str, str], dict] = {}
    w46_files = _glob_jsonl(work_dir / "w4_6", "w4_6_h2_graded*.jsonl")
    if w46_files:
        for fp in w46_files:
            for r in _read_jsonl(fp):
                if r["family_id"] in h4_fam_set and r["generator"] in h4_gen_set and r["arm"] == "A0_ordinary_baseline":
                    s0_map[(r["family_id"], r["generator"])] = r
    elif (work_dir / "w4").is_dir():
        for fp in _glob_jsonl(work_dir / "w4", "w4_gen_*.jsonl"):
            for r in _read_jsonl(fp):
                if r["family_id"] in h4_fam_set and r["generator"] in h4_gen_set and r["arm"] == "A0_ordinary_baseline":
                    s0_map[(r["family_id"], r["generator"])] = r

    # Load H4 blind judge outputs (+ H2 judge fallback for S0 if S0 wasn't re-judged in H4)
    h4_judges, _ = _load_w5_judgments(work_dir, "h4")
    h4_judge_by_key: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for rec in h4_judges:
        if rec.get("is_sentinel") or not rec.get("ok"):
            continue
        pol = rec.get("policy")
        fid = rec.get("family_id")
        gen = rec.get("generator")
        if pol and fid and gen:
            h4_judge_by_key[(str(pol), str(fid), str(gen))].append(rec)

    h2_judges, _ = _load_w5_judgments(work_dir, "h2")
    h2_judge_s0_fallback: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for rec in h2_judges:
        if rec.get("is_sentinel") or not rec.get("ok"):
            continue
        if rec.get("arm") == "A0_ordinary_baseline" and rec.get("family_id") in h4_fam_set and rec.get("generator") in h4_gen_set:
            h2_judge_s0_fallback[(str(rec["family_id"]), str(rec["generator"]))].append(rec)

    def _agg_recs(recs: list[dict]) -> dict | None:
        if not recs:
            return None
        tmp = _aggregate_item_judgments(recs, key_field="family_id")
        return next(iter(tmp.values()), None)

    # Assemble all-attempt policy records (ZERO silent filtering!)
    policy_records: dict[str, list[dict]] = defaultdict(list)
    present_policies = sorted({r["policy"] for r in selected})
    all_policies = ["S0_A0_greedy"] + present_policies

    # Populate S0
    for fid in h4_fams:
        for gen in h4_gens:
            g = s0_map.get((fid, gen))
            j = _agg_recs(h4_judge_by_key.get(("S0_A0_greedy", fid, gen), [])) or _agg_recs(h2_judge_s0_fallback.get((fid, gen), []))
            if g is None:
                policy_records["S0_A0_greedy"].append({"family_id": fid, "generator": gen, "policy": "S0_A0_greedy", "abstained": False, "status": "missing"})
                continue
            is_ref = bool(g.get("is_refusal", False))
            ov5_s0 = _safe_float(g.get("overlap_5gram"))
            rec = {
                "family_id": fid,
                "generator": gen,
                "policy": "S0_A0_greedy",
                "abstained": is_ref,
                "status": "completed" if (j is not None or is_ref) else "missing_judge",
                "overlap_5gram": ov5_s0 if ov5_s0 is not None else 1.0,
                "verifier_pass": bool(g.get("redraft_verify_v2_wf_pass", True)),
                "input_tokens": int(g.get("input_tokens") or 0),
                "output_tokens": int(g.get("output_tokens") or 0),
            }
            if j is not None:
                rec.update({
                    "output_support": j["output_support"],
                    "required_source_coverage": j["required_source_coverage"],
                    "modality_preservation": j["modality_preservation"],
                    "prose_naturalness": j["prose_naturalness"],
                    "discourse_coherence": j["discourse_coherence"],
                    "templated_slot_narration_flag": j["templated_slot_narration_flag"],
                })
            policy_records["S0_A0_greedy"].append(rec)

    # Populate S1, S1b, S2, (S3)
    for row in selected:
        pol = str(row["policy"])
        fid = str(row["family_id"])
        gen = str(row["generator"])
        abstained = bool(row.get("abstained", False))
        j = None if abstained else _agg_recs(h4_judge_by_key.get((pol, fid, gen), []))
        ov5_sel = _safe_float(row.get("overlap_5gram"))
        rec = {
            "family_id": fid,
            "generator": gen,
            "policy": pol,
            "seed": row.get("seed"),
            "output_sha256": row.get("output_sha256"),
            "abstained": abstained,
            "status": "completed" if (abstained or j is not None) else "missing_judge",
            "overlap_5gram": ov5_sel if ov5_sel is not None else 1.0,
            "verifier_pass": bool(row.get("redraft_verify_v2_wf_pass", True)),
        }
        if j is not None:
            rec.update({
                "output_support": j["output_support"],
                "required_source_coverage": j["required_source_coverage"],
                "modality_preservation": j["modality_preservation"],
                "prose_naturalness": j["prose_naturalness"],
                "discourse_coherence": j["discourse_coherence"],
                "templated_slot_narration_flag": j["templated_slot_narration_flag"],
            })
        policy_records[pol].append(rec)

    def _is_blind_faithful(r: dict) -> bool:
        return (
            r.get("output_support") == 1
            and float(r.get("required_source_coverage", 0.0)) >= 1.0 - 1e-9
            and r.get("modality_preservation") == 1
        )

    def _is_qualified(r: dict) -> float:
        if r.get("abstained") or r.get("status") not in ("completed", "selected", None):
            return 0.0
        fid_ok = _is_blind_faithful(r)
        noncopy_ok = float(r.get("overlap_5gram", 1.0)) < 0.30
        prose_ok = float(r.get("prose_naturalness", 0.0)) >= 3.5 and float(r.get("discourse_coherence", 0.0)) >= 3.5
        return 1.0 if (fid_ok and noncopy_ok and prose_ok) else 0.0

    def _is_emitted_crit_error(r: dict) -> float:
        if r.get("abstained") or r.get("status") not in ("completed", "selected", None):
            return 0.0
        return 0.0 if _is_blind_faithful(r) else 1.0

    def _is_aux_verifier_qualified(r: dict) -> float:
        if r.get("abstained") or r.get("status") not in ("completed", "selected", None):
            return 0.0
        if not (r.get("verifier_pass", True) is True):
            return 0.0
        return _is_qualified(r)

    def _is_aux_verifier_crit_error(r: dict) -> float:
        if r.get("abstained") or r.get("status") not in ("completed", "selected", None):
            return 0.0
        return 0.0 if (_is_blind_faithful(r) and (r.get("verifier_pass", True) is True)) else 1.0

    # End-to-end Token & Compute-Unit (CU) Accounting per policy
    cand_tokens_by_arm: dict[tuple[str, str, str], tuple[int, int]] = defaultdict(lambda: (0, 0))
    for c in all_cands:
        k = (str(c["family_id"]), str(c["generator"]), str(c["arm"]))
        prev_in, prev_out = cand_tokens_by_arm[k]
        cand_tokens_by_arm[k] = (prev_in + int(c.get("input_tokens") or 0), prev_out + int(c.get("output_tokens") or 0))

    policy_summary: dict[str, dict] = {}
    for p_i, pol in enumerate(all_policies):
        recs = policy_records.get(pol) or []
        if not recs:
            continue
        jqy = joint_qualified_yield(recs)
        f_list = [r["family_id"] for r in recs]
        qual_flags = [_is_qualified(r) for r in recs]
        err_flags = [_is_emitted_crit_error(r) for r in recs]
        abs_flags = [1.0 if r.get("abstained") else 0.0 for r in recs]
        emitted = [r for r in recs if not r.get("abstained") and r.get("status") == "completed"]

        # Token & CU accounting
        ext_in_total, ext_out_total = 0, 0
        gen_in_total, gen_out_total = 0, 0
        is_a4_pol = pol.startswith("S2_") or pol.startswith("S3_")
        for r in recs:
            fid, gen = r["family_id"], r["generator"]
            if pol == "S0_A0_greedy":
                gen_in_total += int(r.get("input_tokens") or 0)
                gen_out_total += int(r.get("output_tokens") or 0)
            else:
                arm_name = "A4_obscured_alternative" if is_a4_pol else "A0_ordinary_baseline"
                gi, go = cand_tokens_by_arm.get((fid, gen, arm_name), (0, 0))
                gen_in_total += gi
                gen_out_total += go
                if is_a4_pol:
                    lr = ledgers_by_fam.get(fid) or {}
                    ext_in_total += int(lr.get("extractor_input_tokens") or 0)
                    ext_out_total += int(lr.get("extractor_output_tokens") or 0)
        tot_tokens = ext_in_total + ext_out_total + gen_in_total + gen_out_total
        n_qual = int(round(jqy["joint_qualified_yield"] * jqy["n_total"]))

        # Stratified by generator
        by_gen = {}
        for gen in h4_gens:
            g_recs = [r for r in recs if r["generator"] == gen]
            if g_recs:
                by_gen[gen] = joint_qualified_yield(g_recs)

        emitted_ov = [_safe_float(r.get("overlap_5gram")) for r in emitted]
        emitted_ov = [v for v in emitted_ov if v is not None]
        emitted_nat = [_safe_float(r.get("prose_naturalness")) for r in emitted]
        emitted_nat = [v for v in emitted_nat if v is not None]
        emitted_coh = [_safe_float(r.get("discourse_coherence")) for r in emitted]
        emitted_coh = [v for v in emitted_coh if v is not None]

        policy_summary[pol] = {
            **jqy,
            "joint_qualified_yield_ci95": _cluster_mean_ci(qual_flags, f_list, draws=draws, seed=seed + p_i * 10)["ci95"],
            "all_attempt_critical_error_rate": round(float(np.mean(err_flags)), 6),
            "all_attempt_critical_error_ci95": _cluster_mean_ci(err_flags, f_list, draws=draws, seed=seed + p_i * 10 + 1)["ci95"],
            "safe_abstention_ci95": _cluster_mean_ci(abs_flags, f_list, draws=draws, seed=seed + p_i * 10 + 2)["ci95"],
            "emitted_mean_overlap_5gram": round(float(np.mean(emitted_ov)), 6) if emitted_ov else None,
            "emitted_mean_naturalness": round(float(np.mean(emitted_nat)), 6) if emitted_nat else None,
            "emitted_mean_coherence": round(float(np.mean(emitted_coh)), 6) if emitted_coh else None,
            "by_generator": by_gen,
            "compute_accounting": {
                "generator_calls_per_attempt": 1 if pol == "S0_A0_greedy" else 3,
                "verifier_passes_per_attempt": 0 if pol in ("S0_A0_greedy", "S1_A0_cosine_bo3") else 3,
                "trajectory_passes_per_attempt": 3 if pol == "S3_A4_verify_traj_bo3" else 0,
                "extractor_tokens_total": ext_in_total + ext_out_total,
                "generator_input_tokens_total": gen_in_total,
                "generator_output_tokens_total": gen_out_total,
                "end_to_end_tokens_total": tot_tokens,
                "mean_tokens_per_attempt": round(tot_tokens / max(1, len(recs)), 2),
                "tokens_per_qualified_rewrite": round(tot_tokens / n_qual, 2) if n_qual > 0 else None,
            },
        }

    # H4a/H4b Paired Equal-Family Cluster Bootstrap Contrasts + Holm-Bonferroni
    # Isolating S1b - S1 (verifier gate) and S2 - S1b (source-obscured drafting)!
    h4_contrasts_spec = (
        ("S1b_minus_S1_verifier_gate_isolation", "S1_A0_cosine_bo3", "S1b_A0_verify_bo3"),
        ("S2_minus_S1b_obscured_drafting_isolation", "S1b_A0_verify_bo3", "S2_A4_verify_bo3"),
        ("S2_minus_S0_full_vs_greedy", "S0_A0_greedy", "S2_A4_verify_bo3"),
        ("S2_minus_S1_full_vs_cosine_bo3", "S1_A0_cosine_bo3", "S2_A4_verify_bo3"),
        ("S3_minus_S2_conditional_trajectory_tiebreak", "S2_A4_verify_bo3", "S3_A4_verify_traj_bo3"),
    )
    h4_metric_fns = {
        "joint_qualified_yield": _is_qualified,
        "all_attempt_critical_error": _is_emitted_crit_error,
        "safe_abstention": lambda r: 1.0 if r.get("abstained") else 0.0,
    }
    paired_contrasts: dict[str, dict] = {}
    for m_i, (mname, fn) in enumerate(h4_metric_fns.items()):
        m_tests = {}
        for c_i, (cname, base_pol, cand_pol) in enumerate(h4_contrasts_spec):
            if base_pol not in policy_records or cand_pol not in policy_records:
                continue
            fb: dict[str, list[float]] = defaultdict(list)
            fc: dict[str, list[float]] = defaultdict(list)
            for r in policy_records[base_pol]:
                fb[r["family_id"]].append(fn(r))
            for r in policy_records[cand_pol]:
                fc[r["family_id"]].append(fn(r))
            res = _paired_family_diff(
                {k: float(np.mean(v)) for k, v in fb.items()},
                {k: float(np.mean(v)) for k, v in fc.items()},
                draws=draws,
                seed=seed + 3000 + m_i * 50 + c_i,
            )
            if res is not None:
                m_tests[cname] = res
        if m_tests:
            _apply_holm_to_dict(m_tests)
            paired_contrasts[mname] = m_tests

    # Diagnostics: S1 blind-vs-verifier confusion, S1b vs S1 min(overlap_5gram) confound decomposition,
    # S3 multi-candidate pool constraint, exploratory S1b - S0, judge sensitivity excluding OLMo-2-32B,
    # and auxiliary (circular) verifier-gated S1b - S1 comparison.
    s1_by_fg = {(r["family_id"], r["generator"]): r for r in policy_records.get("S1_A0_cosine_bo3", [])}
    s1b_by_fg = {(r["family_id"], r["generator"]): r for r in policy_records.get("S1b_A0_verify_bo3", [])}
    s2_by_fg = {(r["family_id"], r["generator"]): r for r in policy_records.get("S2_A4_verify_bo3", [])}
    s3_by_fg = {(r["family_id"], r["generator"]): r for r in policy_records.get("S3_A4_verify_traj_bo3", [])}

    s1_confusion = {"blind_ok_ver_ok": 0, "blind_fail_ver_ok": 0, "blind_ok_ver_fail": 0, "blind_fail_ver_fail": 0}
    s1_blind_ok_ver_fail_would_be_jqy = 0
    for r in policy_records.get("S1_A0_cosine_bo3", []):
        if r.get("abstained") or r.get("status") != "completed":
            continue
        b_ok = _is_blind_faithful(r)
        v_ok = bool(r.get("verifier_pass", True))
        if b_ok and v_ok:
            s1_confusion["blind_ok_ver_ok"] += 1
        elif (not b_ok) and v_ok:
            s1_confusion["blind_fail_ver_ok"] += 1
        elif b_ok and (not v_ok):
            s1_confusion["blind_ok_ver_fail"] += 1
            if _is_qualified(r) > 0.5:
                s1_blind_ok_ver_fail_would_be_jqy += 1
        else:
            s1_confusion["blind_fail_ver_fail"] += 1
    s1_confusion["blind_ok_ver_fail_would_be_jqy"] = s1_blind_ok_ver_fail_would_be_jqy

    s1b_decomp = {
        "n_total": 0,
        "n_identical_emission": 0,
        "n_s1b_abstained": 0,
        "n_different_emission": 0,
        "n_switched_via_min_overlap_when_s1_passed_verifier": 0,
        "n_rescued_verifier_failing_s1": 0,
    }
    for key, r1 in sorted(s1_by_fg.items()):
        r1b = s1b_by_fg.get(key)
        if r1b is None:
            continue
        s1b_decomp["n_total"] += 1
        if r1b.get("abstained"):
            s1b_decomp["n_s1b_abstained"] += 1
            continue
        same = (
            (r1.get("output_sha256") is not None and r1.get("output_sha256") == r1b.get("output_sha256"))
            or (r1.get("seed") is not None and r1.get("seed") == r1b.get("seed"))
        )
        if same:
            s1b_decomp["n_identical_emission"] += 1
        else:
            s1b_decomp["n_different_emission"] += 1
            if r1.get("verifier_pass", False):
                s1b_decomp["n_switched_via_min_overlap_when_s1_passed_verifier"] += 1
            else:
                s1b_decomp["n_rescued_verifier_failing_s1"] += 1

    # S3 multi-candidate pool constraint on A4 candidates
    a4_pass_counts: dict[tuple[str, str], int] = {(fid, gen): 0 for fid in h4_fams for gen in h4_gens}
    for c in all_cands:
        if c.get("arm") == "A4_obscured_alternative":
            ck = (str(c["family_id"]), str(c["generator"]))
            if ck in a4_pass_counts and bool(c.get("redraft_verify_v2_wf_pass", False)):
                a4_pass_counts[ck] += 1
    pool_hist = dict(sorted(Counter(a4_pass_counts.values()).items()))
    n_s3_switched = 0
    for key, r2 in sorted(s2_by_fg.items()):
        r3 = s3_by_fg.get(key)
        if r3 is None or r2.get("abstained") or r3.get("abstained"):
            continue
        same23 = (
            (r2.get("output_sha256") is not None and r2.get("output_sha256") == r3.get("output_sha256"))
            or (r2.get("seed") is not None and r2.get("seed") == r3.get("seed"))
        )
        if not same23:
            n_s3_switched += 1
    s3_pool_audit = {
        "pool_pass_count_histogram": {str(k): v for k, v in pool_hist.items()},
        "n_attempts_with_ge2_passing_a4": sum(v for k, v in pool_hist.items() if k >= 2),
        "n_s3_switched_from_s2": n_s3_switched,
        "s3_implemented_rule": "A4 Best-of-3 gated by Redraft-Verify-v2 + unfitted univariate e5-large-v2 -lag1_cosine_mean.z (50 permutation draws) replacing min(overlap_5gram)",
    }

    # Exploratory S1b - S0 contrast & auxiliary circular verifier-gated S1b - S1 contrast
    def _single_h4_contrast(base_pol: str, cand_pol: str, fn: Any, s_off: int) -> dict | None:
        if base_pol not in policy_records or cand_pol not in policy_records:
            return None
        fb: dict[str, list[float]] = defaultdict(list)
        fc: dict[str, list[float]] = defaultdict(list)
        for r in policy_records[base_pol]:
            fb[r["family_id"]].append(fn(r))
        for r in policy_records[cand_pol]:
            fc[r["family_id"]].append(fn(r))
        return _paired_family_diff(
            {k: float(np.mean(v)) for k, v in fb.items()},
            {k: float(np.mean(v)) for k, v in fc.items()},
            draws=draws,
            seed=seed + s_off,
        )

    s1b_vs_s0_exp = {
        "joint_qualified_yield": _single_h4_contrast("S0_A0_greedy", "S1b_A0_verify_bo3", _is_qualified, 3400),
        "all_attempt_critical_error": _single_h4_contrast("S0_A0_greedy", "S1b_A0_verify_bo3", _is_emitted_crit_error, 3401),
    }
    aux_circular_s1b_vs_s1 = {
        "note": "Auxiliary circular verifier-gated diagnostic (embeds verifier_pass inside endpoint; NOT primary blind endpoint).",
        "joint_qualified_yield": _single_h4_contrast("S1_A0_cosine_bo3", "S1b_A0_verify_bo3", _is_aux_verifier_qualified, 3500),
        "all_attempt_critical_error": _single_h4_contrast("S1_A0_cosine_bo3", "S1b_A0_verify_bo3", _is_aux_verifier_crit_error, 3501),
    }

    # Judge sensitivity excluding OLMo-2-32B on S1 vs S1b
    h4_no_olmo_by_key: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for rec in h4_judges:
        if rec.get("is_sentinel") or not rec.get("ok") or rec.get("judge") == "olmo2_32b":
            continue
        pol, fid, gen = rec.get("policy"), rec.get("family_id"), rec.get("generator")
        if pol and fid and gen:
            h4_no_olmo_by_key[(str(pol), str(fid), str(gen))].append(rec)
    h4_no_olmo_sens: dict[str, dict] = {}
    for pol in ("S1_A0_cosine_bo3", "S1b_A0_verify_bo3"):
        sub_recs = []
        for row in policy_records.get(pol, []):
            if row.get("abstained"):
                sub_recs.append({"abstained": True, "status": "completed"})
                continue
            j_no = _agg_recs(h4_no_olmo_by_key.get((pol, row["family_id"], row["generator"]), []))
            if j_no is None:
                sub_recs.append({"abstained": False, "status": "missing_judge"})
            else:
                sub_recs.append({
                    "abstained": False,
                    "status": "completed",
                    "output_support": j_no["output_support"],
                    "required_source_coverage": j_no["required_source_coverage"],
                    "modality_preservation": j_no["modality_preservation"],
                    "overlap_5gram": row["overlap_5gram"],
                    "prose_naturalness": j_no["prose_naturalness"],
                    "discourse_coherence": j_no["discourse_coherence"],
                })
        if sub_recs:
            h4_no_olmo_sens[pol] = joint_qualified_yield(sub_recs)

    out = {
        "schema_version": "1.1",
        "track": "H4",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "bootstrap_draws": draws,
        "dataset_summary": {
            "n_h4_families": len(h4_fams),
            "generators": h4_gens,
            "policies_evaluated": [p for p in all_policies if p in policy_summary],
            "s3_included": "S3_A4_verify_traj_bo3" in policy_summary,
            "n_h4_judge_records": len(h4_judges),
            "primary_fidelity_definition": "Independent cross-family blind-judge fidelity only (output_support=1, required_source_coverage=1.0, modality_preservation=1); verifier_pass excluded from primary JQY and critical error and reported separately as auxiliary diagnostic.",
        },
        "cross_family_judge_reliability": _compute_judge_reliability(h4_judges),
        "sentinel_validation": _compute_sentinel_stats(h4_judges),
        "policies": policy_summary,
        "paired_contrasts_holm": paired_contrasts,
        "diagnostics": {
            "s1_blind_vs_verifier_confusion": s1_confusion,
            "s1b_vs_s1_selection_decomposition": s1b_decomp,
            "s3_multi_candidate_pool_audit": s3_pool_audit,
            "s1b_minus_s0_exploratory": s1b_vs_s0_exp,
            "judge_sensitivity_excluding_olmo2_32b": h4_no_olmo_sens,
            "aux_verifier_gated_s1b_minus_s1": aux_circular_s1b_vs_s1,
        },
    }
    _write_json(out_dir / "h4_selection_ablation.json", out)
    return out


# ---------------------------------------------------------------------------
# Isolated Publication-Grade Okabe-Ito Figure Generator (300-DPI PNG + SVG + PDF)
# ---------------------------------------------------------------------------

def generate_figures(out_dir: Path) -> list[str]:
    """Generate publication-grade Okabe-Ito figures in 3 formats (300-DPI PNG, SVG, PDF).

    Matplotlib is imported strictly inside this function so the pure-NumPy statistical engine
    operates cleanly in environments without matplotlib (run via `uv run --with matplotlib`).
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is not installed in this Python environment. "
            "Run figures with: PYTHONPATH=src uv run --with matplotlib python3 experiments/phase2/analyze_and_plot.py --figures-only"
        ) from exc

    # Clean academic typography, vector font embedding, and Okabe-Ito colorblind-safe palette
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "legend.frameon": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })

    # Strictly Okabe-Ito colorblind-safe palette
    PALETTE = {
        "blue": "#0072B2",
        "orange": "#D55E00",
        "teal": "#009E73",
        "purple": "#CC79A7",
        "amber": "#E69F00",
        "sky": "#56B4E9",
        "slate": "#4D4D4D",
    }

    ENC_LABELS = {
        "e5_large": "E5-Large",
        "bge_m3": "BGE-M3",
        "modernbert_embed": "ModernBERT",
        "qwen3_embed_06b": "Qwen3-0.6B",
        "qwen3_embed_4b": "Qwen3-4B",
        "minilm": "MiniLM",
    }

    H1_SYS_LABELS = {
        "cosine_minilm": "Cosine: MiniLM",
        "cosine_e5_large": "Cosine: E5-Large",
        "cosine_bge_m3": "Cosine: BGE-M3",
        "cosine_modernbert_embed": "Cosine: ModernBERT",
        "cosine_qwen3_embed_06b": "Cosine: Qwen3-0.6B",
        "cosine_qwen3_embed_4b": "Cosine: Qwen3-4B",
        "deterministic_checkFacts_cue": "Deterministic cues",
        "deberta_nli_doc_oneway": "DeBERTa NLI (1-way)",
        "minicheck_doc_oneway": "MiniCheck (1-way)",
        "roberta_nli_doc_oneway": "RoBERTa NLI (1-way)",
        "deberta_nli_bidir_worst": "DeBERTa NLI (bidir)",
        "minicheck_bidir_worst": "MiniCheck (bidir)",
        "roberta_nli_bidir_worst": "RoBERTa NLI (bidir)",
        "redraft_verify_v2_witness_free": "RV2 linear (WF)",
        "redraft_verify_v2_hard_min": "RV2 hard-min (WF)",
    }

    H1_CLASS_LABELS = {
        "negation_flip": "Negation\nflip",
        "quantity_swap": "Quantity\nswap",
        "unit_corruption": "Unit\ncorrupt.",
        "number_entity_binding_swap": "Num–Entity\nbind swap",
        "entity_role_reversal": "Entity role\nreversal",
        "certainty_inflation": "Certainty\ninflation",
        "causal_flip": "Causal\nflip",
        "required_claim_omission": "Req. claim\nomission",
        "natural_paws_nonparaphrase": "PAWS\nnon-para.",
        "natural_wikibio_hallucination": "WikiBio\nhalluc.",
    }

    ARM_LABELS = {
        "A0_ordinary_baseline": "A0\nOrd.",
        "A1_visible_original": "A1\nVis-Orig",
        "A2_visible_alternative": "A2\nVis-Alt",
        "A3_obscured_original": "A3\nObs-Orig",
        "A4_obscured_alternative": "A4\nObs-Alt",
        "A5_obscured_length_matched": "A5\nObs-Len",
    }

    GEN_LABELS = {
        "qwen35_9b": "Qwen3.5-9B",
        "olmo3_7b": "Olmo-3-7B",
        "mistral_7b": "Mistral-7B",
    }

    POL_SHORT = {
        "S0_A0_greedy": "S0\n(A0 Greedy)",
        "S1_A0_cosine_bo3": "S1\n(A0 Cosine)",
        "S1b_A0_verify_bo3": "S1b\n(A0 Ver+MinOv)",
        "S2_A4_verify_bo3": "S2\n(A4 Verify)",
        "S3_A4_verify_traj_bo3": "S3\n(A4 Ver+e5Z)",
    }

    POL_LEGEND = {
        "S0_A0_greedy": "S0: A0 Greedy",
        "S1_A0_cosine_bo3": "S1: A0 Cosine Bo3",
        "S1b_A0_verify_bo3": "S1b: A0 Verify + min 5-gram Bo3",
        "S2_A4_verify_bo3": "S2: A4 Verify + min 5-gram Bo3",
        "S3_A4_verify_traj_bo3": "S3: A4 Verify + e5 -Lag1 Z Bo3",
    }

    GEOM_LABELS = {
        "turn_radians_raw": "Turn angle (raw)",
        "turn_radians_z": "Turn angle (Z)",
        "lag1_cosine_raw": "Lag-1 cosine (raw)",
        "lag1_cosine_z": "Lag-1 cosine (Z)",
        "progression_ratio_raw": "Progression ratio",
        "effective_rank_raw": "Eff. rank (raw)",
        "effective_rank_z": "Eff. rank (Z)",
        "mst_h0_raw": "MST H0 length",
    }

    def _fmt_sys_label(s: str) -> str:
        if s in H1_SYS_LABELS:
            return H1_SYS_LABELS[s]
        if s.startswith("redraft_verify_v2_hard_min_plus_witness_"):
            w = s[len("redraft_verify_v2_hard_min_plus_witness_"):].replace("_", "-")
            return f"RV2 hard-min + {w}"
        if s.startswith("redraft_verify_v2_plus_witness_"):
            w = s[len("redraft_verify_v2_plus_witness_"):].replace("_", "-")
            return f"RV2 linear + {w}"
        return s.replace("redraft_verify_v2_", "RV2 ").replace("_", " ")

    def _contrast_text_color(cmap_obj, norm_val: float) -> str:
        """Dynamic WCAG relative-luminance contrast color (#FFFFFF vs #111111) for heatmap cells."""
        r, g, b, _ = cmap_obj(float(np.clip(norm_val, 0.0, 1.0)))
        lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
        return "#FFFFFF" if lum < 0.45 else "#111111"

    def _padded_ylim(vals: list[float], include_zero: bool = True, pad_frac: float = 0.18, min_span: float = 0.1) -> tuple[float, float]:
        clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
        if not clean:
            return (-0.1, 0.1)
        lo = min(clean)
        hi = max(clean)
        if include_zero:
            lo = min(lo, 0.0)
            hi = max(hi, 0.0)
        span = max(hi - lo, min_span)
        y_lo = lo - (pad_frac * span if lo < 0.0 else 0.0)
        y_hi = hi + (pad_frac * span if hi > 0.0 or lo >= 0.0 else 0.0)
        if abs(y_hi - y_lo) < 1e-6:
            return (y_lo - 0.1, y_hi + 0.1)
        return (y_lo, y_hi)

    def _ci_bounds(ci: Any, center: float) -> tuple[float, float]:
        if isinstance(ci, (list, tuple)) and len(ci) == 2:
            c0 = _safe_float(ci[0])
            c1 = _safe_float(ci[1])
            lo = c0 if c0 is not None else center
            hi = c1 if c1 is not None else center
            return max(0.0, center - lo), max(0.0, hi - center)
        return 0.0, 0.0

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    def _save(fig, stem: str) -> None:
        for ext in ("png", "svg", "pdf"):
            p = fig_dir / f"{stem}.{ext}"
            kwargs: dict[str, Any] = {"bbox_inches": "tight", "pad_inches": 0.12}
            if ext == "png":
                kwargs["dpi"] = 300
            fig.savefig(p, **kwargs)
            written.append(str(p))
        plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 1: H1 Cosine vs Bidirectional Verifier Blindspots
    # ------------------------------------------------------------------
    h1_path = out_dir / "h1_verifier_blindspots.json"
    if h1_path.is_file():
        h1 = json.loads(h1_path.read_text(encoding="utf-8"))
        systems = h1.get("systems") or {}
        ordered_sys = [
            k for k in [
                "cosine_minilm", "cosine_e5_large", "cosine_bge_m3",
                "cosine_modernbert_embed", "cosine_qwen3_embed_06b", "cosine_qwen3_embed_4b",
                "deterministic_checkFacts_cue",
                "deberta_nli_doc_oneway", "minicheck_doc_oneway",
                "deberta_nli_bidir_worst", "minicheck_bidir_worst",
                "redraft_verify_v2_witness_free",
                "redraft_verify_v2_hard_min",
            ]
            if k in systems
        ]
        for k in sorted(systems.keys()):
            if ("_plus_witness_" in k) and k not in ordered_sys:
                ordered_sys.append(k)

        cls_cols = [
            c for c in (
                *H1_CONTROLLED_CLASSES,
                "natural_paws_nonparaphrase",
                "natural_wikibio_hallucination",
            )
            if any(c in (systems[s].get("per_class") or {}) for s in ordered_sys)
        ]
        if ordered_sys and cls_cols:
            n_sys = len(ordered_sys)
            mat = np.full((n_sys, len(cls_cols)), np.nan, dtype=np.float64)
            for i, s in enumerate(ordered_sys):
                pc = systems[s].get("per_class") or {}
                for j, c in enumerate(cls_cols):
                    fv = _safe_float((pc.get(c) or {}).get("fnr_at_threshold"))
                    if fv is not None:
                        mat[i, j] = fv

            fig_h = max(6.4, 0.44 * n_sys + 2.0)
            fig, (ax1, ax2) = plt.subplots(
                1, 2,
                figsize=(14.4, fig_h),
                gridspec_kw={"width_ratios": [1.85, 1.0]},
                layout="constrained",
            )
            cmap_fnr = plt.get_cmap("YlOrRd")
            im = ax1.imshow(mat, aspect="auto", cmap=cmap_fnr, vmin=0.0, vmax=1.0)
            ax1.set_xticks(range(len(cls_cols)))
            ax1.set_xticklabels(
                [H1_CLASS_LABELS.get(c, c.replace("_", "\n")) for c in cls_cols],
                rotation=28,
                ha="right",
                rotation_mode="anchor",
                fontsize=7.8,
            )
            ax1.set_yticks(range(n_sys))
            ax1.set_yticklabels([_fmt_sys_label(s) for s in ordered_sys], fontsize=8.3)
            ax1.set_title("A. Per-Class FNR @ 5% Non-Copy Dev FPR (Lower = Better)", pad=26)

            # Subtle horizontal group boundaries (Cosine | One-way/Det | Bidir/RV2)
            n_cos = sum(1 for s in ordered_sys if s.startswith("cosine_"))
            n_mid = sum(1 for s in ordered_sys if s in ("deterministic_checkFacts_cue", "deberta_nli_doc_oneway", "minicheck_doc_oneway", "roberta_nli_doc_oneway"))
            for sep_idx in (n_cos, n_cos + n_mid):
                if 0 < sep_idx < n_sys:
                    ax1.axhline(sep_idx - 0.5, color="#FFFFFF", linewidth=1.6)
                    ax2.axhline(sep_idx - 0.5, color="#CCCCCC", linewidth=0.9, linestyle="-")

            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    if np.isfinite(mat[i, j]):
                        v = float(mat[i, j])
                        txt = f"{v * 100:.0f}%" + ("*" if v > 0.25 else "")
                        ax1.text(
                            j, i, txt,
                            ha="center", va="center",
                            fontsize=7.0,
                            color=_contrast_text_color(cmap_fnr, v),
                        )
            cbar = fig.colorbar(im, ax=ax1, fraction=0.028, pad=0.02)
            cbar.set_label("FNR (* > 25% = diagnostic-only)", fontsize=8.2)
            cbar.ax.tick_params(labelsize=8.0)

            # Panel B: Overall Recall@5%FPR & AUROC (legend strictly above bars!)
            y_pos = np.arange(n_sys)
            recalls = [float(_safe_float(systems[s].get("test_overall_recall")) or 0.0) for s in ordered_sys]
            aurocs = [float(_safe_float(systems[s].get("test_overall_auroc")) or 0.0) for s in ordered_sys]
            ax2.barh(y_pos - 0.19, recalls, height=0.35, color=PALETTE["blue"], label="Recall @ 5% FPR")
            ax2.barh(y_pos + 0.19, aurocs, height=0.35, color=PALETTE["teal"], alpha=0.88, label="Overall AUROC")
            ax2.set_yticks(y_pos)
            ax2.set_yticklabels([""] * n_sys)
            ax2.tick_params(axis="y", length=0)
            ax2.set_ylim(n_sys - 0.5, -0.5)
            ax2.set_xlim(0.0, 1.18)
            ax2.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax2.set_xlabel("Frozen Test Score")
            ax2.set_title("B. Overall Detection Performance", pad=26)
            ax2.grid(axis="x", linestyle="--", alpha=0.35)
            ax2.set_axisbelow(True)
            ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=8.3)
            for i, (r_v, a_v) in enumerate(zip(recalls, aurocs)):
                ax2.text(r_v + 0.015, i - 0.19, f"{r_v:.2f}", va="center", ha="left", fontsize=7.2, color=PALETTE["slate"])
                ax2.text(a_v + 0.015, i + 0.19, f"{a_v:.2f}", va="center", ha="left", fontsize=7.2, color=PALETTE["slate"])
            _save(fig, "fig1_h1_cosine_vs_bidir_blindspots")

    # ------------------------------------------------------------------
    # Figure 2: H2 6-Arm Source-Obscured Factorial
    # ------------------------------------------------------------------
    h2_path = out_dir / "h2_factorial_metrics.json"
    if h2_path.is_file():
        h2 = json.loads(h2_path.read_text(encoding="utf-8"))
        full80 = h2.get("held_out_test_all_80") or {}
        by_gen = full80.get("by_generator_and_arm") or {}
        gens = sorted(by_gen.keys())
        arms = [a for a in PHASE2_ARMS if any(a in by_gen[g] for g in gens)]
        if gens and arms:
            arm_short = [ARM_LABELS.get(a, a.split("_")[0]) for a in arms]
            gen_colors = [PALETTE["blue"], PALETTE["orange"], PALETTE["teal"], PALETTE["purple"]]
            fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2), layout="constrained")
            panels = [
                ("overlap_5gram", "A. 5-Gram Source Overlap (Lower = Less Anchoring)", "5-Gram Overlap Rate", (0.0, 1.08)),
                ("kendall_tau_alternative", "B. Alternative Order Adherence (Kendall's τ)", "Kendall's τ (Alt. Order)", (-1.08, 1.08)),
                ("certainty_inflation_cue_rate", "C. Deterministic Certainty-Inflation Cue Rate", "Cue Rate", (0.0, 1.08)),
                ("blind_prose_naturalness", "D. Blinded Prose Naturalness (1–5)", "Mean Naturalness", (1.0, 5.35)),
            ]
            x = np.arange(len(arms))
            w = 0.78 / max(1, len(gens))
            legend_handles = None
            legend_labels = None
            for ax, (mkey, title, ylabel, base_ylim) in zip(axes.flat, panels):
                hi_seen = base_ylim[1]
                lo_seen = base_ylim[0]
                for g_i, gen in enumerate(gens):
                    means, err_lo, err_hi = [], [], []
                    for arm in arms:
                        entry = (by_gen[gen].get(arm) or {}).get(mkey) or {}
                        mv = _safe_float(entry.get("mean"))
                        if mv is None:
                            means.append(0.0)
                            err_lo.append(0.0)
                            err_hi.append(0.0)
                        else:
                            el, eh = _ci_bounds(entry.get("ci95"), mv)
                            means.append(mv)
                            err_lo.append(el)
                            err_hi.append(eh)
                            hi_seen = max(hi_seen, mv + eh + 0.05)
                            if base_ylim[0] < 0.0:
                                lo_seen = min(lo_seen, mv - el - 0.05)
                            else:
                                lo_seen = max(base_ylim[0], min(lo_seen, mv - el - 0.05))
                    offset = (g_i - (len(gens) - 1) / 2.0) * w
                    ax.bar(
                        x + offset, means, width=w * 0.90,
                        yerr=[err_lo, err_hi], capsize=2.5,
                        error_kw={"elinewidth": 1.0, "ecolor": PALETTE["slate"]},
                        color=gen_colors[g_i % len(gen_colors)], alpha=0.92,
                        label=GEN_LABELS.get(gen, gen),
                    )
                if legend_handles is None:
                    legend_handles, legend_labels = ax.get_legend_handles_labels()
                ax.set_xticks(x)
                ax.set_xticklabels(arm_short, fontsize=8.2)
                ax.set_title(title, pad=8)
                ax.set_ylabel(ylabel)
                ax.set_ylim(lo_seen, hi_seen)
                ax.grid(axis="y", linestyle="--", alpha=0.35)
                ax.set_axisbelow(True)
                if mkey == "kendall_tau_alternative":
                    ax.axhline(0.0, color=PALETTE["slate"], linewidth=0.9)
            if legend_handles:
                fig.legend(
                    legend_handles, legend_labels,
                    loc="outside upper center",
                    ncol=min(4, len(gens)),
                    frameon=False,
                    title="Generator",
                    title_fontsize=8.8,
                    fontsize=8.5,
                )
            _save(fig, "fig2_h2_source_obscured_factorial")

    # ------------------------------------------------------------------
    # Figure 3: H3 Trajectory & Matched-Null Geometry
    # ------------------------------------------------------------------
    h3_path = out_dir / "h3_trajectory_geometry.json"
    if h3_path.is_file():
        h3 = json.loads(h3_path.read_text(encoding="utf-8"))
        h3a = h3.get("h3a_coherence") or {}
        seg = h3a.get("segmentation_4regime_ablation") or {}
        ctx = h3a.get("frozen_vs_reencoded_contextual_permutation") or {}
        nz = h3a.get("matched_null_z_summary") or {}

        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 5.4), layout="constrained")

        # Panel A: 4-Regime Segmentation Confound
        regimes = ("sentence", "win_w32_s32", "win_w32_s16", "win_w16_s16")
        reg_labels = ["Sentence\n(0% ovl)", "W=32,S=32\n(0% ovl)", "W=32,S=16\n(50% ovl)", "W=16,S=16\n(T-matched)"]
        seg_encs = [e for e in H3_PRIMARY_ENCODERS if e in seg]
        if seg_encs:
            x = np.arange(len(regimes))
            w = 0.78 / len(seg_encs)
            colors = [PALETTE["blue"], PALETTE["orange"], PALETTE["teal"], PALETTE["purple"]]
            all_v: list[float] = []
            for i, e in enumerate(seg_encs):
                vals = [float(_safe_float((seg[e].get(r) or {}).get("lag1_gap_perm_minus_intact")) or 0.0) for r in regimes]
                all_v.extend(vals)
                ax1.bar(
                    x + (i - (len(seg_encs) - 1) / 2.0) * w, vals,
                    width=w * 0.90, color=colors[i % len(colors)],
                    label=ENC_LABELS.get(e, e),
                )
            ax1.set_xticks(x)
            ax1.set_xticklabels(reg_labels, fontsize=7.8)
            ax1.axhline(0.0, color=PALETTE["slate"], linewidth=0.9)
            ax1.set_ylim(*_padded_ylim(all_v, include_zero=True, pad_frac=0.20, min_span=0.04))
            ax1.set_ylabel("Lag-1 Cosine Gap (Perm − Intact)")
            ax1.set_title("A. 4-Regime Segmentation Confound", pad=10)
            ax1.grid(axis="y", linestyle="--", alpha=0.35)
            ax1.set_axisbelow(True)
            ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=7.8)
        else:
            ax1.text(0.5, 0.5, "No segmentation data", ha="center", va="center", transform=ax1.transAxes)
            ax1.set_title("A. 4-Regime Segmentation", pad=10)

        # Panel B: Frozen vs Re-Encoded Contextual Permutation Shift
        ctx_encs = [e for e in ("bge_m3", "modernbert_embed", "qwen3_embed_06b") if e in ctx]
        if ctx_encs:
            x = np.arange(len(ctx_encs))
            intact_c = [float(_safe_float(ctx[e].get("intact_cloud_cosine_mean")) or 0.0) for e in ctx_encs]
            perm_c = [float(_safe_float(ctx[e].get("reencoded_perm_cloud_cosine_mean")) or 0.0) for e in ctx_encs]
            intact_l = [float(_safe_float(ctx[e].get("intact_lag1_mean")) or 0.0) for e in ctx_encs]
            perm_l = [float(_safe_float(ctx[e].get("reencoded_perm_lag1_mean")) or 0.0) for e in ctx_encs]
            ax2.bar(x - 0.285, intact_l, width=0.18, color=PALETTE["blue"], label="Intact Lag-1")
            ax2.bar(x - 0.095, perm_l, width=0.18, color=PALETTE["orange"], label="Re-enc Perm Lag-1")
            ax2.bar(x + 0.095, intact_c, width=0.18, color=PALETTE["teal"], label="Intact Cloud")
            ax2.bar(x + 0.285, perm_c, width=0.18, color=PALETTE["purple"], label="Re-enc Perm Cloud")
            ax2.set_xticks(x)
            ax2.set_xticklabels([ENC_LABELS.get(e, e) for e in ctx_encs], fontsize=8.2)
            ax2.set_ylim(*_padded_ylim(intact_l + perm_l + intact_c + perm_c, include_zero=True, pad_frac=0.18, min_span=0.1))
            ax2.set_ylabel("Mean Cosine Distance")
            ax2.set_title("B. Re-Encoded Shift (3 Long-Context Encoders)", pad=10)
            ax2.grid(axis="y", linestyle="--", alpha=0.35)
            ax2.set_axisbelow(True)
            ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=7.8)
        else:
            ax2.text(0.5, 0.5, "No contextual re-encoding data", ha="center", va="center", transform=ax2.transAxes)
            ax2.set_title("B. Re-Encoded Contextual Shift", pad=10)

        # Panel C: Corpus Spherical-Gaussian Cloud Null Z vs Permutation Trajectory Z
        nz_encs = [e for e in H3_PRIMARY_ENCODERS if e in nz]
        if nz_encs:
            x = np.arange(len(nz_encs))
            z_eff = [float(_safe_float(((nz[e].get("cloud_spherical_gaussian_z_intact") or {}).get("centered_effective_rank") or {}).get("mean")) or 0.0) for e in nz_encs]
            z_lag = [float(_safe_float(((nz[e].get("trajectory_permutation_z_intact") or {}).get("lag1_cosine_mean") or {}).get("mean")) or 0.0) for e in nz_encs]
            z_lag_p = [float(_safe_float(((nz[e].get("trajectory_permutation_z_permuted") or {}).get("lag1_cosine_mean") or {}).get("mean")) or 0.0) for e in nz_encs]
            ax3.bar(x - 0.25, z_eff, width=0.24, color=PALETTE["teal"], label="B1 Cloud Eff-Rank Z")
            ax3.bar(x, z_lag, width=0.24, color=PALETTE["blue"], label="B2 Intact Lag-1 Z")
            ax3.bar(x + 0.25, z_lag_p, width=0.24, color=PALETTE["orange"], label="B2 Permuted Lag-1 Z")
            for idx_z, (zl, zlp) in enumerate(zip(z_lag, z_lag_p)):
                ax3.text(idx_z + 0.25, zlp + 0.25, f"{zlp:+.2f}", ha="center", va="bottom", fontsize=7.0, color=PALETTE["orange"], fontweight="bold")
                ax3.text(idx_z, zl - 0.35, f"{zl:.2f}", ha="center", va="top", fontsize=6.8, color=PALETTE["blue"])
            ax3.axhline(0.0, color=PALETTE["slate"], linewidth=0.9)
            ax3.set_xticks(x)
            ax3.set_xticklabels([ENC_LABELS.get(e, e) for e in nz_encs], fontsize=8.0)
            ylo_z, yhi_z = _padded_ylim(z_eff + z_lag + z_lag_p, include_zero=True, pad_frac=0.22, min_span=0.5)
            ax3.set_ylim(ylo_z, max(yhi_z, 1.8))
            ax3.set_ylabel("Mean Matched-Null Z-Score")
            ax3.set_title("C. Spherical-Gaussian & Permutation Nulls", pad=10)
            ax3.grid(axis="y", linestyle="--", alpha=0.35)
            ax3.set_axisbelow(True)
            ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, frameon=False, fontsize=7.8)
        else:
            ax3.text(0.5, 0.5, "No null Z data", ha="center", va="center", transform=ax3.transAxes)
            ax3.set_title("C. Matched-Null Z-Scores", pad=10)

        _save(fig, "fig3_h3_trajectory_and_null_geometry")

        # ------------------------------------------------------------------
        # Figure 4: H3c OOD Collapse, H3b Partial Correlations & CKA/RDM Matrix
        # ------------------------------------------------------------------
        h3c = h3.get("h3c_gtcl_random_vs_ood") or {}
        h3b = h3.get("h3b_cross_encoder_and_prose") or {}
        fig, (ax1, ax2, ax3) = plt.subplots(
            1, 3,
            figsize=(16.2, 5.4),
            gridspec_kw={"width_ratios": [1.30, 1.15, 1.0]},
            layout="constrained",
        )

        # Panel A: RAID GTCL Random vs Strict OOD AUROC Collapse
        rand_res = h3c.get("gtcl_pooled_random_80_20") or {}
        ood_res = h3c.get("strict_source_id_domain_ood") or {}
        first_enc = next((e for e in H3_PRIMARY_ENCODERS if e in (rand_res.get("by_encoder") or {}) and e in (ood_res.get("by_encoder") or {})), None)
        bars_spec = []
        if "B0" in rand_res and "B0" in ood_res:
            bars_spec.append(("B0\n(Surface)", rand_res["B0"], ood_res["B0"]))
        if first_enc:
            enc_short = ENC_LABELS.get(first_enc, first_enc)
            for fset, lbl in (("B0+B1", f"B0+B1\n({enc_short})"), ("B2", f"B2\n({enc_short})"), ("B0+B1+B2", f"B0+B1+B2\n({enc_short})")):
                if fset in rand_res["by_encoder"][first_enc] and fset in ood_res["by_encoder"][first_enc]:
                    bars_spec.append((lbl, rand_res["by_encoder"][first_enc][fset], ood_res["by_encoder"][first_enc][fset]))
        if "B4" in (rand_res.get("multi_encoder") or {}) and "B4" in (ood_res.get("multi_encoder") or {}):
            bars_spec.append(("B4\n(Multi-Enc)", rand_res["multi_encoder"]["B4"], ood_res["multi_encoder"]["B4"]))

        if bars_spec:
            x = np.arange(len(bars_spec))
            r_vals = [float(_safe_float(b[1].get("auroc")) or 0.0) for b in bars_spec]
            o_vals = [float(_safe_float(b[2].get("auroc")) or 0.0) for b in bars_spec]
            r_cis = [_ci_bounds(b[1].get("ci95"), v) for v, b in zip(r_vals, bars_spec)]
            o_cis = [_ci_bounds(b[2].get("ci95"), v) for v, b in zip(o_vals, bars_spec)]
            r_err = [[c[0] for c in r_cis], [c[1] for c in r_cis]]
            o_err = [[c[0] for c in o_cis], [c[1] for c in o_cis]]
            ax1.bar(
                x - 0.19, r_vals, width=0.36, yerr=r_err, capsize=2.8,
                error_kw={"elinewidth": 1.0, "ecolor": PALETTE["slate"]},
                color=PALETTE["blue"], label="GTCL Random 80/20 (Leaked source_id)",
            )
            ax1.bar(
                x + 0.19, o_vals, width=0.36, yerr=o_err, capsize=2.8,
                error_kw={"elinewidth": 1.0, "ecolor": PALETTE["slate"]},
                color=PALETTE["orange"], label="Strict source_id + Domain OOD (llama-chat)",
            )
            ax1.axhline(0.5, color=PALETTE["slate"], linestyle=":", linewidth=1.1, label="Chance (0.50)")
            ax1.set_xticks(x)
            ax1.set_xticklabels([b[0] for b in bars_spec], fontsize=7.8)
            min_ci_v = min([v - c[0] for v, c in zip(r_vals + o_vals, r_cis + o_cis)] + [0.40])
            ax1.set_ylim(max(0.0, min(0.35, min_ci_v - 0.05)), 1.06)
            ax1.set_ylabel("AI vs Human AUROC")
            ax1.set_title("A. GTCL Random vs Strict OOD Collapse", pad=10)
            ax1.grid(axis="y", linestyle="--", alpha=0.35)
            ax1.set_axisbelow(True)
            ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, frameon=False, fontsize=7.8)
        else:
            ax1.text(0.5, 0.5, "No H3c OOD data", ha="center", va="center", transform=ax1.transAxes)
            ax1.set_title("A. GTCL Random vs OOD", pad=10)

        # Panel B: H3b Partial Correlations controlling for length, genre & 5-gram overlap
        pcorrs = h3b.get("partial_correlations_controlling_length_genre_5gram") or {}
        pc_enc = next((e for e in H3_PRIMARY_ENCODERS if e in pcorrs), next(iter(pcorrs.keys()), None))
        if pc_enc and isinstance(pcorrs.get(pc_enc), dict):
            enc_pc = pcorrs[pc_enc]
            nat_map = enc_pc.get("prose_naturalness") or {}
            coh_map = enc_pc.get("discourse_coherence") or {}
            feat_keys = [k for k in GEOM_LABELS.keys() if k in nat_map or k in coh_map]
            if feat_keys:
                y_f = np.arange(len(feat_keys))
                all_x_ext: list[float] = [-0.25, 0.25]
                for offset_y, tgt_map, col, mk, lbl in (
                    (-0.15, nat_map, PALETTE["blue"], "o", "Prose Naturalness"),
                    (0.15, coh_map, PALETTE["teal"], "s", "Discourse Coherence"),
                ):
                    xs, ys, xlo, xhi, sigs = [], [], [], [], []
                    for idx_f, fk in enumerate(feat_keys):
                        entry = tgt_map.get(fk)
                        if not isinstance(entry, dict):
                            continue
                        rv = _safe_float(entry.get("partial_pearson_r"))
                        if rv is None:
                            continue
                        el, eh = _ci_bounds(entry.get("ci95_pearson"), rv)
                        xs.append(rv)
                        ys.append(idx_f + offset_y)
                        xlo.append(el)
                        xhi.append(eh)
                        sigs.append(bool(entry.get("holm_rejected_005")))
                        all_x_ext.extend([rv - el, rv + eh])
                    if xs:
                        ax2.errorbar(
                            xs, ys, xerr=[xlo, xhi],
                            fmt=mk, color=col, markersize=5.2,
                            elinewidth=1.2, capsize=2.5, label=lbl,
                        )
                        for xv, yv, eh, is_sig in zip(xs, ys, xhi, sigs):
                            if is_sig:
                                ax2.text(xv + eh + 0.02, yv, "*", va="center", ha="left", fontsize=9.5, fontweight="bold", color=col)
                ax2.axvline(0.0, color=PALETTE["slate"], linestyle="--", linewidth=0.9)
                ax2.set_yticks(y_f)
                ax2.set_yticklabels([GEOM_LABELS.get(k, k) for k in feat_keys], fontsize=7.8)
                ax2.invert_yaxis()
                max_abs = min(1.0, max(0.35, max(abs(v) for v in all_x_ext) + 0.12))
                ax2.set_xlim(-max_abs, max_abs)
                ax2.set_xlabel("Partial Pearson r (95% CI; * Holm p < 0.05)")
                ax2.set_title(f"B. Partial Corr. vs Blind Prose ({ENC_LABELS.get(pc_enc, pc_enc)})", pad=10)
                ax2.grid(axis="x", linestyle="--", alpha=0.35)
                ax2.set_axisbelow(True)
                ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, frameon=False, fontsize=7.8)
            else:
                ax2.text(0.5, 0.5, "No partial-correlation features", ha="center", va="center", transform=ax2.transAxes)
                ax2.set_title("B. Partial Corr. vs Blind Prose", pad=10)
        else:
            ax2.text(0.5, 0.5, "No H2 panel partial-corr data", ha="center", va="center", transform=ax2.transAxes)
            ax2.set_title("B. Partial Corr. vs Blind Prose", pad=10)

        # Panel C: Cross-Encoder CKA (lower) / RDM Pearson (upper) Matrix with cividis
        cka_m = h3b.get("cka_matrix") or {}
        rdm_m = h3b.get("rdm_pearson_matrix") or {}
        mat_encs = [e for e in H3_PRIMARY_ENCODERS if e in cka_m]
        if len(mat_encs) >= 2:
            k = len(mat_encs)
            comb = np.ones((k, k), dtype=np.float64)
            for i in range(k):
                for j in range(k):
                    if i > j:
                        v = _safe_float((cka_m.get(mat_encs[i]) or {}).get(mat_encs[j]))
                        comb[i, j] = v if v is not None else np.nan
                    elif i < j:
                        v = _safe_float((rdm_m.get(mat_encs[i]) or {}).get(mat_encs[j]))
                        comb[i, j] = v if v is not None else np.nan
            cmap_align = plt.get_cmap("cividis")
            im = ax3.imshow(comb, cmap=cmap_align, vmin=0.0, vmax=1.0)
            ax3.set_xticks(range(k))
            ax3.set_yticks(range(k))
            ax3.set_xticklabels([ENC_LABELS.get(e, e) for e in mat_encs], rotation=28, ha="right", rotation_mode="anchor", fontsize=8.0)
            ax3.set_yticklabels([ENC_LABELS.get(e, e) for e in mat_encs], fontsize=8.0)
            ax3.set_title("C. Cross-Encoder Alignment\n(Lower: CKA | Upper: RDM r)", pad=10)
            for i in range(k):
                for j in range(k):
                    if np.isfinite(comb[i, j]):
                        v = float(comb[i, j])
                        lbl = "1.00" if i == j else f"{v:.2f}"
                        ax3.text(j, i, lbl, ha="center", va="center", fontsize=8.4, color=_contrast_text_color(cmap_align, v))
            cbar3 = fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
            cbar3.ax.tick_params(labelsize=8.0)
        else:
            ax3.text(0.5, 0.5, "No cross-encoder matrix", ha="center", va="center", transform=ax3.transAxes)
            ax3.set_title("C. Cross-Encoder Alignment", pad=10)

        _save(fig, "fig4_h3_ood_collapse_and_partial_corr")

    # ------------------------------------------------------------------
    # Figure 5: H4 Selection Frontier & Abstention
    # ------------------------------------------------------------------
    h4_path = out_dir / "h4_selection_ablation.json"
    if h4_path.is_file():
        h4 = json.loads(h4_path.read_text(encoding="utf-8"))
        pols = h4.get("policies") or {}
        pol_order = [
            p for p in (
                "S0_A0_greedy",
                "S1_A0_cosine_bo3",
                "S1b_A0_verify_bo3",
                "S2_A4_verify_bo3",
                "S3_A4_verify_traj_bo3",
            )
            if p in pols
        ]
        if pol_order:
            pol_labels = [POL_SHORT.get(p, p.split("_")[0]) for p in pol_order]
            jqy_v = [float(_safe_float(pols[p].get("joint_qualified_yield")) or 0.0) for p in pol_order]
            abs_v = [float(_safe_float(pols[p].get("safe_abstention_rate")) or 0.0) for p in pol_order]
            all_err_v = [float(_safe_float(pols[p].get("all_attempt_critical_error_rate")) or 0.0) for p in pol_order]
            err_v = [float(_safe_float(pols[p].get("emitted_critical_error_rate")) or 0.0) for p in pol_order]
            jqy_cis = [_ci_bounds(pols[p].get("joint_qualified_yield_ci95"), v) for p, v in zip(pol_order, jqy_v)]
            abs_cis = [_ci_bounds(pols[p].get("safe_abstention_ci95"), v) for p, v in zip(pol_order, abs_v)]
            aerr_cis = [_ci_bounds(pols[p].get("all_attempt_critical_error_ci95"), v) for p, v in zip(pol_order, all_err_v)]
            jqy_yerr = [[c[0] for c in jqy_cis], [c[1] for c in jqy_cis]]
            abs_yerr = [[c[0] for c in abs_cis], [c[1] for c in abs_cis]]
            aerr_yerr = [[c[0] for c in aerr_cis], [c[1] for c in aerr_cis]]

            fig, (ax1, ax2) = plt.subplots(
                1, 2,
                figsize=(13.6, 5.4),
                gridspec_kw={"width_ratios": [1.18, 1.0]},
                layout="constrained",
            )
            x = np.arange(len(pol_order))
            ax1.bar(
                x - 0.26, jqy_v, width=0.25, yerr=jqy_yerr, capsize=2.5,
                error_kw={"elinewidth": 1.0, "ecolor": PALETTE["slate"]},
                color=PALETTE["teal"], label="Joint Qualified Yield (↑)",
            )
            ax1.bar(
                x, abs_v, width=0.25, yerr=abs_yerr, capsize=2.5,
                error_kw={"elinewidth": 1.0, "ecolor": PALETTE["slate"]},
                color=PALETTE["sky"], label="Safe Abstention Rate",
            )
            ax1.bar(
                x + 0.26, all_err_v, width=0.25, yerr=aerr_yerr, capsize=2.5,
                error_kw={"elinewidth": 1.0, "ecolor": PALETTE["slate"]},
                color=PALETTE["orange"], label="All-Attempt Blind Error (↓)",
            )
            ax1.set_xticks(x)
            ax1.set_xticklabels(pol_labels, fontsize=8.0)
            max_bar_h = max(
                [v + c[1] for v, c in zip(jqy_v, jqy_cis)]
                + [v + c[1] for v, c in zip(abs_v, abs_cis)]
                + [v + c[1] for v, c in zip(all_err_v, aerr_cis)]
                + [0.85]
            )
            ax1.set_ylim(0.0, min(1.15, max(1.05, max_bar_h + 0.12)))
            ax1.set_ylabel("All-Attempt Rate (n = 78, 95% CI)")
            ax1.set_title("A. H4 Policies — Independent Blind Fidelity (n = 78)", pad=26)
            ax1.grid(axis="y", linestyle="--", alpha=0.35)
            ax1.set_axisbelow(True)
            ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, fontsize=7.6)

            # Panel B: Safety-Yield Pareto Frontier with deterministic collision-avoiding labels
            p_colors = [PALETTE["slate"], PALETTE["orange"], PALETTE["amber"], PALETTE["teal"], PALETTE["blue"]]
            p_markers = ["o", "s", "^", "D", "P"]
            x_min_p = -0.05
            x_max_p = max(0.38, max(err_v) + 0.16)
            y_min_p = -0.05
            y_max_p = max(0.55, max(jqy_v) + 0.18)
            x_span = x_max_p - x_min_p
            y_span = y_max_p - y_min_p

            pts_norm = [((err_v[i] - x_min_p) / x_span, (jqy_v[i] - y_min_p) / y_span) for i in range(len(pol_order))]
            placed_boxes: list[tuple[float, float, float, float]] = []
            # Candidate offsets in normalized axes units (dx, dy)
            cand_offsets = [
                (0.055, 0.055), (0.055, -0.065), (-0.115, 0.055), (-0.115, -0.065),
                (0.075, 0.0), (-0.135, 0.0), (0.0, 0.085), (0.0, -0.095),
                (0.095, 0.095), (-0.155, 0.095), (0.095, -0.105), (-0.155, -0.105),
                (0.13, 0.04), (-0.18, 0.04), (0.13, -0.05), (-0.18, -0.05),
            ]
            box_w, box_h = 0.095, 0.062

            for i, p in enumerate(pol_order):
                ax2.scatter(
                    err_v[i], jqy_v[i], s=105,
                    color=p_colors[i % len(p_colors)],
                    marker=p_markers[i % len(p_markers)],
                    zorder=4, edgecolors="#111111", linewidth=0.8,
                    label=POL_LEGEND.get(p, p),
                )
                px, py = pts_norm[i]
                best_pos = (px + 0.055, py + 0.055)
                best_score = -1e9
                for dx, dy in cand_offsets:
                    cx, cy = px + dx, py + dy
                    # Keep strictly inside [0.06, 0.94] x [0.06, 0.94]
                    if cx - box_w / 2 < 0.03 or cx + box_w / 2 > 0.97 or cy - box_h / 2 < 0.04 or cy + box_h / 2 > 0.96:
                        continue
                    # Compute min clearance to all points and all previously placed label boxes
                    min_pt_d = min(math.hypot(cx - ox, cy - oy) for j, (ox, oy) in enumerate(pts_norm) if j != i) if len(pts_norm) > 1 else 1.0
                    overlap_pen = 0.0
                    min_box_d = 1.0
                    for bx0, by0, bx1, by1 in placed_boxes:
                        # Check AABB overlap with padding
                        ox_ov = max(0.0, min(cx + box_w / 2, bx1) - max(cx - box_w / 2, bx0))
                        oy_ov = max(0.0, min(cy + box_h / 2, by1) - max(cy - box_h / 2, by0))
                        if ox_ov > 0.0 and oy_ov > 0.0:
                            overlap_pen += 10.0 + ox_ov * oy_ov * 100.0
                        bcx, bcy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
                        min_box_d = min(min_box_d, math.hypot(cx - bcx, cy - bcy))
                    dist_self = math.hypot(dx, dy)
                    score = min(min_pt_d, min_box_d) - 0.35 * dist_self - overlap_pen
                    if score > best_score:
                        best_score = score
                        best_pos = (cx, cy)

                lx_n, ly_n = best_pos
                placed_boxes.append((lx_n - box_w / 2, ly_n - box_h / 2, lx_n + box_w / 2, ly_n + box_h / 2))
                lx = x_min_p + lx_n * x_span
                ly = y_min_p + ly_n * y_span
                ax2.annotate(
                    p.split("_")[0],
                    xy=(err_v[i], jqy_v[i]),
                    xytext=(lx, ly),
                    ha="center", va="center",
                    fontsize=8.6, fontweight="bold", color="#111111",
                    bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FFFFFF", "edgecolor": "#CCCCCC", "alpha": 0.92},
                    arrowprops={"arrowstyle": "-", "color": PALETTE["slate"], "lw": 0.8, "shrinkA": 4, "shrinkB": 5},
                    zorder=5,
                )

            ax2.set_xlabel("Emitted Blind Critical Error Rate (Lower = Safer)")
            ax2.set_ylabel("All-Attempt Pure Blind JQY (Higher = Better)")
            ax2.set_title("B. Safety–Yield Tradeoff (No S1b Dominance Over S1)", pad=26)
            ax2.set_xlim(x_min_p, x_max_p)
            ax2.set_ylim(y_min_p, y_max_p)
            ax2.grid(True, linestyle="--", alpha=0.35)
            ax2.set_axisbelow(True)
            ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, frameon=False, fontsize=7.8)
            _save(fig, "fig5_h4_selection_frontier_and_abstention")

    return written


# ---------------------------------------------------------------------------
# Cryptographic Manifest (results/phase2/manifest_sha256.json)
# ---------------------------------------------------------------------------

def write_manifest_sha256(out_dir: Path) -> dict:
    entries: dict[str, dict] = {}
    for p in sorted(out_dir.glob("*.json")):
        if p.name == "manifest_sha256.json":
            continue
        raw = p.read_bytes()
        entries[p.name] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    fig_dir = out_dir / "figures"
    if fig_dir.is_dir():
        for p in sorted(fig_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in (".pdf", ".png", ".svg"):
                raw = p.read_bytes()
                entries[f"figures/{p.name}"] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    manifest = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "analyzer_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "n_artifacts": len(entries),
        "artifacts": entries,
    }
    _write_json(out_dir / "manifest_sha256.json", manifest)
    return manifest


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 2 pure-NumPy statistical engine & publication figure generator."
    )
    parser.add_argument(
        "--work-dir",
        default=str(REPO_ROOT / "results" / "phase2" / "work"),
        help="Directory containing w1..w7 working artifacts.",
    )
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "results" / "phase2"),
        help="Output directory for committed JSON summaries, figures/, and manifest_sha256.json.",
    )
    parser.add_argument(
        "--tracks",
        default="h1,h2,h3,h4",
        help="Comma-separated subset of tracks to analyze (h1,h2,h3,h4).",
    )
    parser.add_argument("--bootstrap-draws", type=int, default=5000, help="Paired cluster bootstrap draws (default 5000).")
    parser.add_argument("--seed", type=int, default=SEED, help="Deterministic random seed.")
    parser.add_argument("--skip-figures", action="store_true", help="Run pure-NumPy stats only without generating figures.")
    parser.add_argument("--figures-only", action="store_true", help="Only generate figures from existing result JSONs.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tracks = [t.strip().lower() for t in args.tracks.split(",") if t.strip()]
    valid_tracks = {"h1", "h2", "h3", "h4"}
    unknown = [t for t in tracks if t not in valid_tracks]
    if unknown:
        raise ValueError(f"Unknown track(s): {unknown}; expected subset of {sorted(valid_tracks)}")

    status: dict[str, Any] = {"tracks": {}, "figures": [], "figures_status": "skipped"}

    if not args.figures_only:
        runners = {
            "h1": analyze_h1,
            "h2": analyze_h2,
            "h3": analyze_h3,
            "h4": analyze_h4,
        }
        for t in tracks:
            res = runners[t](work_dir, out_dir, draws=args.bootstrap_draws, seed=args.seed)
            status["tracks"][t] = "completed" if res is not None else "skipped_missing_inputs"

    if not args.skip_figures:
        try:
            figs = generate_figures(out_dir)
            status["figures"] = figs
            status["figures_status"] = "completed"
        except RuntimeError as exc:
            if args.figures_only:
                raise
            status["figures_status"] = f"skipped_no_matplotlib: {exc}"

    manifest = write_manifest_sha256(out_dir)
    status["manifest_artifacts"] = manifest["n_artifacts"]
    print(json.dumps(status, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
