"""Source-family splitting and paired equal-family bootstrap."""
import hashlib
import math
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


def _finite_mean(values):
    # Sum before dividing to preserve small terms between opposite signs.
    try:
        return math.fsum(values) / len(values)
    except OverflowError:
        # A finite mean may have an overflowing sum or intermediate partial.
        return float(sum(Fraction(float(value)) for value in values) / len(values))


def paired_family_bootstrap(rows, seed=0, draws=2000, confidence=0.95):
    integer(seed, "seed")
    integer(draws, "draws", 100)
    require(finite_number(confidence) and 0 < confidence < 1, "confidence must be between zero and one")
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
        baseline, candidate = values
        if type(baseline) is not type(candidate) and any(
            type(value) is int and abs(value) > 2**53 for value in values
        ):
            # Subtract exact representations before rounding to float;
            # converting an adjacent integer first can erase the difference.
            try:
                difference = float(Fraction(candidate) - Fraction(baseline))
            except OverflowError:
                difference = math.inf
        else:
            difference = candidate - baseline
        require(finite_number(difference), "paired difference overflow")
        groups.setdefault(family, []).append(float(difference))
    require(len(groups) >= 2, "at least two independent source families required")
    means = np.array([_finite_mean(groups[k]) for k in sorted(groups)])
    rng = np.random.default_rng(seed)
    estimates = np.array([_finite_mean(means[rng.integers(len(means), size=len(means))]) for _ in range(draws)])
    tail = (1 - confidence) / 2
    # Only scale when linear percentile interpolation risks overflow.
    scale = float(np.max(np.abs(estimates)))
    interval_scale = scale if scale > np.finfo(float).max / 2 else 1.0
    return {"estimand": "equal-source-family mean of paired candidate-minus-baseline differences", "families": len(groups), "pairs": len(rows), "mean_difference": _finite_mean(means), "confidence": confidence, "percentile_interval": [float(x) for x in (np.quantile(estimates / interval_scale, [tail, 1-tail]) * interval_scale)], "draws": draws, "seed": seed, "warning": "Descriptive percentile bootstrap; not a guarantee, causal effect, or correction for multiple/adaptive comparisons. Positive is better only for metrics defined that way."}
