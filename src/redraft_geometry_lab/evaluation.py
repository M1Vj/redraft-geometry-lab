"""Source-family splitting and paired equal-family bootstrap."""
import hashlib
import math
import sys
from fractions import Fraction
import numpy as np
from .records import require, nonempty, integer


def finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def family_split(rows, seed="research-v1", fractions=(0.6, 0.2, 0.2)):
    nonempty(seed, "seed")
    require(isinstance(rows, list), "rows must be a list")
    require(isinstance(fractions, (tuple, list)) and len(fractions) == 3 and all(finite_number(x) and x > 0 for x in fractions), "three positive finite split fractions required")
    require(abs(sum(fractions) - 1) < 1e-12, "split fractions must sum to one")
    out = {"train": [], "validation": [], "test": []}
    seen = set()
    for row in rows:
        require(isinstance(row, dict), "row must be an object")
        row_id = nonempty(row.get("id"), "id")
        family = nonempty(row.get("source_family"), "source_family")
        require(row_id not in seen, "duplicate row id")
        seen.add(row_id)
        # Length-prefixed seed avoids delimiter collisions; family never includes label.
        key = f"{len(seed)}:{seed}{family}".encode("utf-8")
        value = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") / 2**64
        group = "train" if value < fractions[0] else "validation" if value < sum(fractions[:2]) else "test"
        out[group].append(row_id)
    return {"assignments": out, "seed": seed, "fractions": list(fractions), "warning": "Hash split may be empty or imbalanced; inspect before training. Related source families must be resolved upstream. This is not a domain/generator holdout."}


def _sum_requires_exact(maximum, count):
    # Bound every partial sum independently of order, with rounding headroom.
    return maximum >= sys.float_info.max / (2 * count)


def _finite_mean(values, exact=False):
    if exact:
        return float(sum(Fraction(float(value)) for value in values) / len(values))
    # Sum before dividing to preserve small terms between opposite signs.
    return math.fsum(values) / len(values)


def _linear_percentile(sorted_values, quantile, denominator):
    # Only interpolate the two endpoints; global scaling can erase the lower
    # endpoint when the draws span many orders of magnitude.
    index = quantile * (len(sorted_values) - 1)
    lower = math.floor(index)
    upper = math.ceil(index)
    left, right = sorted_values[lower], sorted_values[upper]
    weight = Fraction(index - lower)
    return float((left + weight * (right - left)) / denominator)


def _exact_difference(baseline, candidate):
    if type(baseline) is not type(candidate) and any(
        type(value) is int and abs(value) > 2**53 for value in (baseline, candidate)
    ):
        # Subtract exact representations before rounding to float;
        # converting an adjacent integer first can erase the difference.
        try:
            return float(Fraction(candidate) - Fraction(baseline))
        except OverflowError:
            return math.inf
    return candidate - baseline


def _grouped_differences(rows):
    require(isinstance(rows, list), "rows must be a list")
    groups, seen = {}, set()
    for row in rows:
        require(isinstance(row, dict), "row must be an object")
        key = nonempty(row.get("id"), "id")
        require(key not in seen, "duplicate pair id")
        seen.add(key)
        family = nonempty(row.get("source_family"), "source_family")
        values = [row.get(k) for k in ("baseline", "candidate")]
        require(all(finite_number(x) for x in values), "paired metrics must be finite numbers")
        difference = _exact_difference(values[0], values[1])
        require(finite_number(difference), "paired difference overflow")
        groups.setdefault(family, []).append(float(difference))
    require(len(groups) >= 2, "at least two independent source families required")
    return [groups[key] for key in sorted(groups)]


def paired_family_bootstrap(rows, seed=0, draws=2000, confidence=0.95):
    integer(seed, "seed")
    integer(draws, "draws", 100)
    require(finite_number(confidence) and 0 < confidence < 1, "confidence must be between zero and one")
    groups = _grouped_differences(rows)
    # Rounding each family mean can erase a residual before opposite signs meet.
    # Carry a shared denominator so each draw only sums Python integers.
    means = [sum(map(Fraction, values)) / len(values) for values in groups]
    common = math.lcm(*(mean.denominator for mean in means))
    weights = [mean.numerator * (common // mean.denominator) for mean in means]
    count = len(weights)
    denominator = common * count
    rng = np.random.default_rng(seed)
    estimates = sorted(
        sum(map(weights.__getitem__, rng.integers(count, size=count).tolist()))
        for _ in range(draws)
    )
    tail = (1 - confidence) / 2
    return {
        "estimand": "equal-source-family mean of paired candidate-minus-baseline differences",
        "families": len(groups),
        "pairs": len(rows),
        "mean_difference": float(Fraction(sum(weights), denominator)),
        "confidence": confidence,
        "percentile_interval": [
            _linear_percentile(estimates, tail, denominator),
            _linear_percentile(estimates, 1 - tail, denominator),
        ],
        "draws": draws,
        "seed": seed,
        "warning": "Descriptive percentile bootstrap; not a guarantee, causal effect, or correction for multiple/adaptive comparisons. Positive is better only for metrics defined that way.",
    }


def paired_family_bootstrap_pvalue(rows, seed=20261204, draws=5000, confidence=0.95):
    """Equal-source-family paired bootstrap with exact sign-flip two-sided p-value."""
    base = paired_family_bootstrap(rows, seed=seed, draws=draws, confidence=confidence)
    means = np.array([
        _finite_mean(values, _sum_requires_exact(max(map(abs, values)), len(values)))
        for values in _grouped_differences(rows)
    ], dtype=np.float64)
    n_fam = len(means)
    max_abs = float(np.max(np.abs(means)))
    exact = _sum_requires_exact(max_abs, n_fam)
    rng = np.random.default_rng(seed + 17)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(draws, n_fam))
    if exact:
        exact_means = [Fraction(float(v)) for v in means]
        obs_frac = abs(sum(exact_means))
        exceed = 0
        for row_signs in signs:
            stat = abs(sum(m if s > 0 else -m for s, m in zip(row_signs, exact_means)))
            if stat >= obs_frac:
                exceed += 1
        p_value = float((1 + exceed) / (draws + 1))
    else:
        means_list = means.tolist()
        obs_sum = abs(math.fsum(means_list))
        tol = 1e-15 * max(1.0, obs_sum)
        exceed = 0
        for row_signs in signs.tolist():
            stat = abs(math.fsum(s * m for s, m in zip(row_signs, means_list)))
            if stat >= obs_sum - tol:
                exceed += 1
        p_value = float((1 + exceed) / (draws + 1))
    return {**base, "two_sided_p_value": p_value}


def holm_bonferroni(p_values, alpha=0.05):
    """Holm-Bonferroni step-down FWER adjustment preserving original input order."""
    require(isinstance(p_values, (list, tuple)) and len(p_values) >= 1, "nonempty sequence of p-values required")
    require(finite_number(alpha) and 0 < alpha < 1, "alpha must be in (0, 1)")
    vals = []
    for p in p_values:
        require(finite_number(p) and 0.0 <= p <= 1.0, "every p-value must be finite in [0, 1]")
        vals.append(float(p))
    m = len(vals)
    order = sorted(range(m), key=lambda i: vals[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        cand = min(1.0, vals[idx] * (m - rank))
        running_max = max(running_max, cand)
        adjusted[idx] = running_max
    rejected = [p <= alpha for p in adjusted]
    return {"alpha": float(alpha), "m": m, "raw_p_values": vals, "adjusted_p_values": adjusted, "rejected": rejected}


def krippendorff_alpha_interval(ratings_matrix, level="interval"):
    """Exact Krippendorff's alpha for nominal or interval reliability matrices.

    ratings_matrix: shape (n_raters, n_items); None or NaN entries mark missing ratings.
    """
    require(isinstance(ratings_matrix, (list, tuple)) and len(ratings_matrix) >= 2, "at least 2 raters required")
    require(level in ("interval", "nominal"), "level must be 'interval' or 'nominal'")
    n_raters = len(ratings_matrix)
    n_items = len(ratings_matrix[0])
    require(n_items >= 2 and all(len(row) == n_items for row in ratings_matrix), "rectangular ratings matrix with >= 2 items required")

    units = []
    all_values = []
    for j in range(n_items):
        vals = []
        for i in range(n_raters):
            v = ratings_matrix[i][j]
            if v is None:
                continue
            if isinstance(v, bool):
                v = int(v)
            if isinstance(v, (int, float)) and math.isnan(float(v)):
                continue
            vals.append(float(v))
        if len(vals) >= 2:
            units.append(vals)
            all_values.extend(vals)
    n_total = len(all_values)
    if n_total < 2 or not units:
        return None

    def diff_sq(a, b):
        if level == "nominal":
            return 0.0 if a == b else 1.0
        return (a - b) ** 2

    # Observed disagreement Do
    do_num = 0.0
    for vals in units:
        m_u = len(vals)
        pair_sum = 0.0
        for a_idx in range(m_u):
            for b_idx in range(m_u):
                if a_idx != b_idx:
                    pair_sum += diff_sq(vals[a_idx], vals[b_idx])
        do_num += pair_sum / (m_u - 1)
    d_o = do_num / n_total

    # Expected disagreement De
    arr = np.asarray(all_values, dtype=np.float64)
    if level == "interval":
        # sum_{i != j} (v_i - v_j)^2 = 2 * N * sum((v - mean)^2)
        d_e = float(2.0 * np.sum((arr - arr.mean()) ** 2) / (n_total - 1))
    else:
        _, counts = np.unique(arr, return_counts=True)
        d_e = float((n_total * n_total - np.sum(counts * counts)) / (n_total * (n_total - 1)))
    if d_e <= 1e-15:
        return 1.0 if d_o <= 1e-15 else 0.0
    return float(1.0 - d_o / d_e)


def gwet_ac1(ratings_matrix):
    """Gwet's AC1 and raw percent agreement for categorical/binary rater matrices.

    Robust to the prevalence paradox where Krippendorff's alpha collapses despite >90%
    raw agreement on skewed binary rubric axes.
    """
    require(isinstance(ratings_matrix, (list, tuple)) and len(ratings_matrix) >= 2, "at least 2 raters required")
    n_raters = len(ratings_matrix)
    n_items = len(ratings_matrix[0])
    require(n_items >= 1 and all(len(row) == n_items for row in ratings_matrix), "rectangular ratings matrix required")

    unit_lists = []
    categories = set()
    for j in range(n_items):
        vals = []
        for i in range(n_raters):
            v = ratings_matrix[i][j]
            if v is None or (isinstance(v, float) and math.isnan(v)):
                continue
            if isinstance(v, bool):
                v = int(v)
            vals.append(v)
            categories.add(v)
        if len(vals) >= 2:
            unit_lists.append(vals)
    if not unit_lists:
        return {"ac1": None, "raw_agreement": None, "n_items_paired": 0, "n_categories": 0}
    cats = sorted(categories, key=lambda x: str(x))
    q = len(cats)
    n_paired = len(unit_lists)
    pa_sum = 0.0
    cat_props = {c: 0.0 for c in cats}
    for vals in unit_lists:
        r_i = len(vals)
        agree_pairs = 0.0
        for c in cats:
            r_ic = sum(1 for v in vals if v == c)
            agree_pairs += r_ic * (r_ic - 1)
            cat_props[c] += r_ic / r_i
        pa_sum += agree_pairs / (r_i * (r_i - 1))
    p_a = pa_sum / n_paired
    if q < 2:
        return {"ac1": 1.0, "raw_agreement": float(p_a), "n_items_paired": n_paired, "n_categories": q}
    pi_k = {c: cat_props[c] / n_paired for c in cats}
    p_e = sum(pi_k[c] * (1.0 - pi_k[c]) for c in cats) / (q - 1)
    ac1 = 1.0 if (1.0 - p_e) <= 1e-15 else (p_a - p_e) / (1.0 - p_e)
    return {
        "ac1": float(ac1),
        "raw_agreement": float(p_a),
        "expected_chance_agreement": float(p_e),
        "n_items_paired": n_paired,
        "n_categories": q,
    }


def _auroc(scores, labels):
    """Exact rank-based AUROC where label=1 means positive/faithful and label=0 means corrupted."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    # Exact tie-aware Mann-Whitney U
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    n_pos = len(pos)
    n_neg = len(neg)
    u = float(ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0)
    return float(u / (n_pos * n_neg))


def per_class_fnr_at_fpr(
    dev_scores,
    dev_labels,
    test_scores,
    test_labels,
    test_classes,
    target_fpr=0.05,
    dev_is_exact_copy=None,
    diagnostic_only_fnr_threshold=0.25,
    test_is_exact_copy=None,
):
    """Calibrate threshold strictly on non-identical Dev positives and audit Frozen Test FNR.

    Convention: higher score = more faithful; label=1 is faithful positive, label=0 is corrupted.
    Exact copies are excluded from the Dev 5% FPR calibration pool and reported separately as
    an exact-copy sanity check. When `test_is_exact_copy` is supplied, non-copy Test FPR and
    non-copy Test AUROC are also reported alongside pooled Test metrics.
    """
    require(0.0 < float(target_fpr) < 1.0, "target_fpr must be in (0, 1)")
    d_scores = np.asarray(dev_scores, dtype=np.float64)
    d_labels = np.asarray(dev_labels, dtype=np.int64)
    t_scores = np.asarray(test_scores, dtype=np.float64)
    t_labels = np.asarray(test_labels, dtype=np.int64)
    require(len(d_scores) == len(d_labels) and len(d_scores) > 0, "dev_scores and dev_labels must have equal positive length")
    require(len(t_scores) == len(t_labels) == len(test_classes) and len(t_scores) > 0, "test arrays must have equal positive length")

    if dev_is_exact_copy is None:
        exact_mask = np.zeros(len(d_scores), dtype=bool)
    else:
        exact_mask = np.asarray(dev_is_exact_copy, dtype=bool)
        require(len(exact_mask) == len(d_scores), "dev_is_exact_copy length mismatch")

    dev_noncopy_pos = d_scores[(d_labels == 1) & (~exact_mask)]
    require(len(dev_noncopy_pos) >= 10, "at least 10 non-identical Dev positives required for calibration")

    # Threshold t such that P(score < t | non-copy positive) <= target_fpr
    threshold = float(np.quantile(dev_noncopy_pos, float(target_fpr), method="lower"))
    dev_fpr = float(np.mean(dev_noncopy_pos < threshold))

    exact_pos = d_scores[(d_labels == 1) & exact_mask]
    exact_copy_fpr = float(np.mean(exact_pos < threshold)) if len(exact_pos) else None

    # Test evaluation
    test_pos_mask = t_labels == 1
    test_neg_mask = t_labels == 0
    test_fpr = float(np.mean(t_scores[test_pos_mask] < threshold)) if np.any(test_pos_mask) else None
    # FNR on corruptions = fraction of corrupted pairs (label=0) falsely ACCEPTED (score >= threshold)
    test_fnr = float(np.mean(t_scores[test_neg_mask] >= threshold)) if np.any(test_neg_mask) else None
    overall_auroc = _auroc(t_scores, t_labels)

    if test_is_exact_copy is None:
        test_exact_mask = np.array([c == "exact_copy_sanity" for c in test_classes], dtype=bool)
    else:
        test_exact_mask = np.asarray(test_is_exact_copy, dtype=bool)
        require(len(test_exact_mask) == len(t_scores), "test_is_exact_copy length mismatch")
    test_noncopy_pos_mask = test_pos_mask & (~test_exact_mask)
    test_noncopy_fpr = (
        float(np.mean(t_scores[test_noncopy_pos_mask] < threshold))
        if np.any(test_noncopy_pos_mask)
        else None
    )
    if np.any(test_noncopy_pos_mask) and np.any(test_neg_mask):
        nc_mask = test_noncopy_pos_mask | test_neg_mask
        test_noncopy_auroc = _auroc(t_scores[nc_mask], t_labels[nc_mask])
    else:
        test_noncopy_auroc = None

    per_class = {}
    for cls in sorted(set(test_classes)):
        cls_mask = np.array([c == cls for c in test_classes], dtype=bool)
        neg_cls = cls_mask & test_neg_mask
        pos_cls = cls_mask & test_pos_mask
        if np.any(neg_cls):
            fnr_c = float(np.mean(t_scores[neg_cls] >= threshold))
            # Class AUROC vs all test positives
            cls_scores = np.concatenate([t_scores[test_pos_mask], t_scores[neg_cls]])
            cls_labels = np.concatenate([np.ones(int(test_pos_mask.sum()), dtype=np.int64), np.zeros(int(neg_cls.sum()), dtype=np.int64)])
            auroc_c = _auroc(cls_scores, cls_labels)
            per_class[cls] = {
                "n_corrupted": int(neg_cls.sum()),
                "fnr_at_threshold": fnr_c,
                "recall_at_threshold": float(1.0 - fnr_c),
                "auroc_vs_positives": auroc_c,
                "gate_status": "diagnostic-only" if fnr_c > float(diagnostic_only_fnr_threshold) else "machine-gated",
            }
        elif np.any(pos_cls):
            per_class[cls] = {
                "n_positive": int(pos_cls.sum()),
                "fpr_at_threshold": float(np.mean(t_scores[pos_cls] < threshold)),
            }

    return {
        "target_fpr": float(target_fpr),
        "threshold": threshold,
        "dev_noncopy_positives": int(len(dev_noncopy_pos)),
        "dev_realized_fpr": dev_fpr,
        "dev_exact_copy_sanity_fpr": exact_copy_fpr,
        "test_realized_fpr": test_fpr,
        "test_noncopy_positives": int(test_noncopy_pos_mask.sum()),
        "test_noncopy_realized_fpr": test_noncopy_fpr,
        "test_noncopy_overall_auroc": test_noncopy_auroc,
        "test_overall_fnr": test_fnr,
        "test_overall_recall": float(1.0 - test_fnr) if test_fnr is not None else None,
        "test_overall_auroc": overall_auroc,
        "per_class": per_class,
    }


def joint_qualified_yield(records, max_5gram_overlap=0.30, min_naturalness=3.5, min_coherence=3.5):
    """All-attempt-denominator Joint Qualified Yield strictly using independent blind fidelity.

    Every record in `records` remains in the denominator. Abstentions (`abstained=True`)
    are counted explicitly as safe non-edits rather than qualified rewrites.
    Primary fidelity strictly checks independent cross-family blind-judge axes
    (`output_support == 1`, `required_source_coverage >= 1.0`, `modality_preservation == 1`)
    and never embeds `verifier_pass` into the evaluation endpoint; when `verifier_pass` is
    present on emitted rows, verifier-gated figures are reported separately as auxiliary
    diagnostics (`verifier_pass_rate`, `aux_verifier_gated_jqy`, and confusion counts).
    """
    require(isinstance(records, list) and len(records) > 0, "nonempty records list required")
    n_total = len(records)
    n_abstained = 0
    n_error_or_missing = 0
    n_emitted = 0
    n_emitted_critical_error = 0
    n_fidelity_pass = 0
    n_noncopy_pass = 0
    n_prose_pass = 0
    n_joint_qualified = 0
    n_verifier_pass = 0
    n_aux_verifier_jqy = 0
    n_aux_verifier_crit_err = 0
    n_blind_ok_ver_fail = 0

    for row in records:
        require(isinstance(row, dict), "each record must be an object")
        if row.get("abstained") is True:
            n_abstained += 1
            continue
        if row.get("status") not in ("completed", "selected", None):
            n_error_or_missing += 1
            continue
        n_emitted += 1
        fid_ok = (
            row.get("output_support") == 1
            and float(row.get("required_source_coverage", 0.0)) >= 1.0 - 1e-9
            and row.get("modality_preservation") == 1
        )
        ver_ok = row.get("verifier_pass", True) is True
        if ver_ok:
            n_verifier_pass += 1
        if not fid_ok:
            n_emitted_critical_error += 1
        else:
            n_fidelity_pass += 1
            if not ver_ok:
                n_blind_ok_ver_fail += 1
        if not (fid_ok and ver_ok):
            n_aux_verifier_crit_err += 1
        noncopy_ok = float(row.get("overlap_5gram", 1.0)) < float(max_5gram_overlap)
        if noncopy_ok:
            n_noncopy_pass += 1
        prose_ok = (
            float(row.get("prose_naturalness", 0.0)) >= float(min_naturalness)
            and float(row.get("discourse_coherence", 0.0)) >= float(min_coherence)
        )
        if prose_ok:
            n_prose_pass += 1
        if fid_ok and noncopy_ok and prose_ok:
            n_joint_qualified += 1
            if ver_ok:
                n_aux_verifier_jqy += 1

    return {
        "n_total": n_total,
        "n_emitted": n_emitted,
        "n_abstained": n_abstained,
        "n_error_or_missing": n_error_or_missing,
        "joint_qualified_yield": float(n_joint_qualified / n_total),
        "safe_abstention_rate": float(n_abstained / n_total),
        "all_attempt_critical_error_rate": float(n_emitted_critical_error / n_total),
        "emitted_critical_error_rate": float(n_emitted_critical_error / n_emitted) if n_emitted else 0.0,
        "all_attempt_fidelity_rate": float(n_fidelity_pass / n_total),
        "all_attempt_noncopy_rate": float(n_noncopy_pass / n_total),
        "all_attempt_prose_rate": float(n_prose_pass / n_total),
        "verifier_pass_rate": float(n_verifier_pass / n_total),
        "aux_verifier_gated_jqy": float(n_aux_verifier_jqy / n_total),
        "aux_verifier_gated_all_attempt_critical_error_rate": float(n_aux_verifier_crit_err / n_total),
        "aux_verifier_gated_emitted_critical_error_rate": float(n_aux_verifier_crit_err / n_emitted) if n_emitted else 0.0,
        "blind_faithful_verifier_rejected_count": n_blind_ok_ver_fail,
    }
