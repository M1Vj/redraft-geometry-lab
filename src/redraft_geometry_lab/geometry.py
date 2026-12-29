"""Order-sensitive trajectory and order-invariant cloud diagnostics.

All geometry uses unit-normalized sentence rows. No human-likeness target or
preferred direction is implied by a numeric value.
"""
import numpy as np
from .records import EmbeddingRecord, require


def _rdm(record):
    similarity = np.clip(record.vectors @ record.vectors.T, -1.0, 1.0)
    distance = 1.0 - similarity
    np.fill_diagonal(distance, 0.0)
    return distance


def _summary(values):
    if len(values) == 0:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    a = np.asarray(values)
    return {"n": len(a), "mean": float(a.mean()), "std": float(a.std()), "min": float(a.min()), "max": float(a.max())}


def analyze(record):
    record = record.revalidated() if isinstance(record, EmbeddingRecord) else EmbeddingRecord.from_dict(record)
    rdm = _rdm(record)
    n, dimension = record.vectors.shape
    upper = rdm[np.triu_indices(n, 1)]
    centered = record.vectors - record.vectors.mean(axis=0)
    # SVD avoids constructing a potentially huge dimension x dimension covariance.
    spectrum = np.linalg.svd(centered, compute_uv=False) ** 2
    total = float(spectrum.sum())
    if total <= 1e-24:
        effective_rank = stable_rank = 0.0
    else:
        probabilities = spectrum[spectrum > total * 1e-14] / total
        effective_rank = float(np.exp(-np.sum(probabilities * np.log(probabilities))))
        stable_rank = total / float(spectrum.max())
    steps = np.diff(record.vectors, axis=0)
    norms = np.linalg.norm(steps, axis=1)
    valid = norms > 1e-12
    turns = []
    for i in range(len(steps) - 1):
        if valid[i] and valid[i + 1]:
            cosine = np.clip(np.dot(steps[i] / norms[i], steps[i + 1] / norms[i + 1]), -1, 1)
            turns.append(float(np.arccos(cosine)))
    lag = {str(k): _summary(np.diag(rdm, k)) for k in (1, 2, 3)}
    return {
        "schema_version": "1.0", "document_id": record.document_id,
        "text_sha256": record.text_sha256, "source_family": record.source_family,
        "units": n, "dimension": dimension, "provenance": record.provenance,
        "cloud": {"pairwise_cosine_distance": _summary(upper), "centered_effective_rank": effective_rank, "centered_stable_rank": stable_rank},
        "trajectory": {"lag_cosine_distance": lag, "chord_step": _summary(norms), "turn_radians": _summary(turns), "degenerate_steps": int((~valid).sum()), "endpoint_cosine_distance": float(rdm[0, -1])},
        "interpretation": "Measurements only; no authorship, fidelity, readability or humanization verdict.",
    }


def compare_spaces(left, right):
    left = left.revalidated() if isinstance(left, EmbeddingRecord) else EmbeddingRecord.from_dict(left)
    right = right.revalidated() if isinstance(right, EmbeddingRecord) else EmbeddingRecord.from_dict(right)
    for key in ("document_id", "source_family", "text_sha256", "text_length", "sentence_ids", "sentence_hashes", "spans"):
        require(getattr(left, key) == getattr(right, key), f"unaligned records: {key}")
    require(left.provenance["segmentation_revision"] == right.provenance["segmentation_revision"], "unaligned segmentation revisions")
    n = len(left.sentence_ids)
    ix = np.triu_indices(n, 1)
    a, b = _rdm(left)[ix], _rdm(right)[ix]
    correlation = None
    if len(a) >= 2 and np.ptp(a) > 0 and np.ptp(b) > 0:
        # Pearson depends on relative variation, not absolute distance magnitude.
        # Shift before centering to retain variation near a shared offset.
        ac, bc = a - a[0], b - b[0]
        ac -= ac.mean()
        bc -= bc.mean()
        ac /= np.linalg.norm(ac)
        bc /= np.linalg.norm(bc)
        correlation = float(np.clip(np.dot(ac, bc), -1.0, 1.0))
    return {"schema_version": "1.0", "document_id": left.document_id, "text_sha256": left.text_sha256,
            "pairs": len(a), "left_dimension": left.vectors.shape[1], "right_dimension": right.vectors.shape[1],
            "distance_pearson": correlation, "distance_mean_absolute_difference": float(np.mean(np.abs(a - b))),
            "undefined_reason": "insufficient or constant pairwise distances" if correlation is None else None,
            "interpretation": "Agreement of aligned within-space relations, not coordinate reconstruction or semantic equivalence."}


def _as_unit_matrix(vectors, name="vectors"):
    arr = np.asarray(vectors, dtype=np.float64)
    require(arr.ndim == 2 and arr.shape[0] >= 2 and arr.shape[1] >= 2, f"{name} must be a 2D matrix with shape >= (2, 2)")
    require(bool(np.isfinite(arr).all()), f"{name} must contain finite numbers")
    scales = np.max(np.abs(arr), axis=1)
    require(bool((scales > 0).all()), f"{name} cannot contain zero rows")
    scaled = arr / scales[:, None]
    norms = np.linalg.norm(scaled, axis=1)
    return scaled / norms[:, None]


def centered_linear_cka(left_vectors, right_vectors):
    """Exact centered linear CKA (Kornblith et al., 2019) via centered Gram matrices.

    Safe for n << d; invariant to orthogonal rotations and positive isotropic scaling.
    Returns None for zero variance in either cloud of float64 unit rows.
    There is no absolute tolerance. Tiny differences survive if representable
    after normalization, but can be dominated by rounding at machine precision.
    """
    x = _as_unit_matrix(left_vectors, "left_vectors")
    y = _as_unit_matrix(right_vectors, "right_vectors")
    require(x.shape[0] == y.shape[0], "CKA requires matched row counts")

    def centered_gram(unit):
        # Shift before averaging so repeated rows center to exactly zero.
        # CKA is scale invariant: rescale deviations before squaring to keep
        # a nonconstant cloud from underflowing in the Gram products.
        shifted = unit - unit[0]
        scale = np.max(np.abs(shifted))
        if scale == 0:
            return None
        shifted /= scale
        shifted -= shifted.mean(axis=0, keepdims=True)
        return shifted @ shifted.T

    kx = centered_gram(x)
    if kx is None:
        return None
    ky = centered_gram(y)
    if ky is None:
        return None
    numerator = np.sum(kx * ky)
    denominator = np.sqrt(np.sum(kx * kx)) * np.sqrt(np.sum(ky * ky))
    return float(np.clip(numerator / denominator, 0.0, 1.0))


def mst_h0_total_length(vectors, metric="cosine"):
    """Exact Prim's minimum spanning tree total edge length (H0 persistence sum).

    Order-invariant cloud summary on unit-normalized rows.
    """
    unit = _as_unit_matrix(vectors, "vectors")
    n = unit.shape[0]
    if metric == "cosine":
        dist = 1.0 - np.clip(unit @ unit.T, -1.0, 1.0)
    elif metric == "euclidean":
        sq = np.maximum(0.0, 2.0 - 2.0 * np.clip(unit @ unit.T, -1.0, 1.0))
        dist = np.sqrt(sq)
    else:
        raise ValueError(f"unsupported metric: {metric}")
    np.fill_diagonal(dist, 0.0)
    in_tree = np.zeros(n, dtype=bool)
    in_tree[0] = True
    min_edge = dist[0].copy()
    total = 0.0
    for _ in range(n - 1):
        masked = np.where(in_tree, np.inf, min_edge)
        nxt = int(np.argmin(masked))
        total += float(masked[nxt])
        in_tree[nxt] = True
        min_edge = np.minimum(min_edge, dist[nxt])
    return float(total)


def progression_ratio(vectors):
    """Net endpoint chord displacement divided by cumulative step path length in [0, 1]."""
    unit = _as_unit_matrix(vectors, "vectors")
    steps = np.diff(unit, axis=0)
    path_len = float(np.sum(np.linalg.norm(steps, axis=1)))
    if path_len <= 1e-12:
        return 0.0
    net = float(np.linalg.norm(unit[-1] - unit[0]))
    return float(np.clip(net / path_len, 0.0, 1.0))


def recurrence_rate(vectors, threshold=0.25):
    """Fraction of non-adjacent sentence pairs (|i-j| >= 2) within cosine distance threshold."""
    unit = _as_unit_matrix(vectors, "vectors")
    n = unit.shape[0]
    if n < 3:
        return None
    dist = 1.0 - np.clip(unit @ unit.T, -1.0, 1.0)
    ii, jj = np.triu_indices(n, 2)
    return float(np.mean(dist[ii, jj] <= float(threshold)))


def _mst_from_dist(dist):
    n = dist.shape[0]
    in_tree = np.zeros(n, dtype=bool)
    in_tree[0] = True
    min_edge = dist[0].copy()
    total = 0.0
    for _ in range(n - 1):
        masked = np.where(in_tree, np.inf, min_edge)
        nxt = int(np.argmin(masked))
        total += float(masked[nxt])
        in_tree[nxt] = True
        min_edge = np.minimum(min_edge, dist[nxt])
    return float(total)


def _raw_cloud_scalars(unit, rdm=None):
    n = unit.shape[0]
    if rdm is None:
        rdm = 1.0 - np.clip(unit @ unit.T, -1.0, 1.0)
        np.fill_diagonal(rdm, 0.0)
    upper = rdm[np.triu_indices(n, 1)]
    centered = unit - unit.mean(axis=0, keepdims=True)
    # Gram eigvalsh is O(n^3 + n^2 d) vs O(n^2 d + n d) SVD; mathematically identical to svals**2
    gram = centered @ centered.T
    spectrum = np.maximum(0.0, np.linalg.eigvalsh(gram))
    total = float(spectrum.sum())
    if total <= 1e-24:
        eff_rank = stable_rank = 0.0
    else:
        probs = spectrum[spectrum > total * 1e-14] / total
        eff_rank = float(np.exp(-np.sum(probs * np.log(probs))))
        stable_rank = total / float(spectrum.max())
    return {
        "pairwise_cosine_mean": float(upper.mean()),
        "centered_effective_rank": eff_rank,
        "centered_stable_rank": stable_rank,
        "mst_h0_cosine_length": _mst_from_dist(rdm),
    }


def _raw_trajectory_scalars(unit, rdm=None):
    n = unit.shape[0]
    if rdm is None:
        rdm = 1.0 - np.clip(unit @ unit.T, -1.0, 1.0)
        np.fill_diagonal(rdm, 0.0)
    steps = np.diff(unit, axis=0)
    norms = np.linalg.norm(steps, axis=1)
    valid = norms > 1e-12
    turn_mean = None
    if n >= 3:
        pair_valid = valid[:-1] & valid[1:]
        if np.any(pair_valid):
            u1 = steps[:-1][pair_valid] / norms[:-1][pair_valid, None]
            u2 = steps[1:][pair_valid] / norms[1:][pair_valid, None]
            cos_vals = np.clip(np.einsum("ij,ij->i", u1, u2), -1.0, 1.0)
            turn_mean = float(np.mean(np.arccos(cos_vals)))
    path_len = float(np.sum(norms))
    prog = float(np.clip(np.linalg.norm(unit[-1] - unit[0]) / path_len, 0.0, 1.0)) if path_len > 1e-12 else 0.0
    if n >= 3:
        ii, jj = np.triu_indices(n, 2)
        rec = float(np.mean(rdm[ii, jj] <= 0.25))
    else:
        rec = None
    lag1 = np.diag(rdm, 1)
    lag2 = np.diag(rdm, 2) if n >= 3 else np.array([], dtype=np.float64)
    return {
        "lag1_cosine_mean": float(lag1.mean()),
        "lag2_cosine_mean": float(lag2.mean()) if len(lag2) else None,
        "chord_step_mean": float(norms.mean()),
        "turn_radians_mean": turn_mean,
        "progression_ratio": prog,
        "recurrence_rate": rec,
    }


def _raw_cloud_and_trajectory_scalars(unit):
    rdm = 1.0 - np.clip(unit @ unit.T, -1.0, 1.0)
    np.fill_diagonal(rdm, 0.0)
    return {
        "cloud": _raw_cloud_scalars(unit, rdm=rdm),
        "trajectory": _raw_trajectory_scalars(unit, rdm=rdm),
    }


def fit_corpus_spherical_gaussian(corpus_vectors, shrinkage=0.05):
    """Fit corpus/genre-level shrunk Gaussian moments for spherical-projected cloud nulls.

    Avoids the n << d per-document rank-collapse artifact (Quigley 2026)
    by estimating (mean, shrunk covariance) on the training/genre sentence pool (N_sent >> d)
    and storing a compact low-rank + isotropic sampling factor.
    """
    unit = _as_unit_matrix(corpus_vectors, "corpus_vectors")
    require(0.0 <= float(shrinkage) <= 1.0, "shrinkage must be in [0, 1]")
    n_samples, dim = unit.shape
    alpha = float(shrinkage)
    if n_samples <= dim and alpha < 0.10:
        alpha = 0.10
    mean = unit.mean(axis=0)
    centered = unit - mean[None, :]
    # Economy SVD gives exact shrunk covariance sampling in O(min(N, d)^2 * max(N, d))
    _, svals, vt = np.linalg.svd(centered, full_matrices=False)
    denom = max(1, n_samples - 1)
    var_eigs = (svals ** 2) / denom
    iso_var = float(np.sum(var_eigs) / dim)
    return {
        "schema_version": "1.0",
        "mean": mean,
        "basis_vt": vt,
        "std_eigs": np.sqrt(np.maximum(0.0, (1.0 - alpha) * var_eigs)),
        "iso_std": float(np.sqrt(max(0.0, alpha * iso_var))),
        "n_samples": int(n_samples),
        "dimension": int(dim),
        "shrinkage": alpha,
    }


def _sample_spherical_gaussian(model, n_rows, rng):
    dim = model["dimension"]
    k = len(model["std_eigs"])
    # Z = mean + (g_k * std_eigs) @ V^T + iso_std * g_d, then project onto S^{d-1}
    z = np.broadcast_to(model["mean"], (n_rows, dim)).copy()
    if k > 0:
        g_k = rng.standard_normal((n_rows, k))
        z += (g_k * model["std_eigs"][None, :]) @ model["basis_vt"]
    if model["iso_std"] > 0.0:
        z += model["iso_std"] * rng.standard_normal((n_rows, dim))
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    # Guard against exact-zero draw on extreme degeneracy
    zero_mask = norms[:, 0] <= 1e-12
    if np.any(zero_mask):
        z[zero_mask] = 0.0
        z[zero_mask, 0] = 1.0
        norms = np.linalg.norm(z, axis=1, keepdims=True)
    return z / norms


def matched_null_zscores(vectors, corpus_null_model=None, n_draws=100, seed=20261204, cloud_null_cache=None):
    """Compute matched-null Z-scores with strict B1 (cloud) vs B2 (trajectory) separation.

    - Cloud metrics (B1: pairwise cosine, effective/stable rank, MST/H0) are standardized
      against corpus/genre-level spherical-projected Gaussian draws (when corpus_null_model
      is supplied). Never fits a rank-(n-1) per-document Gaussian covariance.
    - Ordered trajectory metrics (B2: lag-1/2, chord step, turning angle, progression,
      recurrence) are standardized against within-document frozen-vector permutations.
    """
    unit = _as_unit_matrix(vectors, "vectors")
    require(type(n_draws) is int and n_draws >= 10, "n_draws must be an integer >= 10")
    require(type(seed) is int, "seed must be an integer")
    n, dim = unit.shape
    rdm = 1.0 - np.clip(unit @ unit.T, -1.0, 1.0)
    np.fill_diagonal(rdm, 0.0)
    raw = {
        "cloud": _raw_cloud_scalars(unit, rdm=rdm),
        "trajectory": _raw_trajectory_scalars(unit, rdm=rdm),
    }
    rng = np.random.default_rng(seed)

    def _summarize_null(raw_map, draws_list):
        out = {}
        for k, obs in raw_map.items():
            vals = [d[k] for d in draws_list if d[k] is not None]
            if obs is None or len(vals) < 2:
                out[k] = {"raw": obs, "null_mean": None, "null_std": None, "z": None}
                continue
            arr = np.asarray(vals, dtype=np.float64)
            mu = float(arr.mean())
            sd = float(arr.std(ddof=1))
            z = float((obs - mu) / sd) if sd > 1e-12 else None
            out[k] = {"raw": float(obs), "null_mean": mu, "null_std": sd, "z": z}
        return out

    # B2: within-document frozen-vector permutation null (strictly order-sensitive; reuses rdm, zero SVD/MST!)
    perm_draws = []
    for _ in range(n_draws):
        idx = rng.permutation(n)
        perm_draws.append(_raw_trajectory_scalars(unit[idx], rdm=rdm[np.ix_(idx, idx)]))
    trajectory_z = _summarize_null(raw["trajectory"], perm_draws)

    # B1: corpus-level spherical-projected Gaussian null (strictly cloud metrics; depends only on (model, n))
    cloud_z = None
    if corpus_null_model is not None:
        require(corpus_null_model.get("dimension") == dim, "corpus_null_model dimension mismatch")
        if cloud_null_cache is not None:
            if n not in cloud_null_cache:
                cache_rng = np.random.default_rng(int(seed) + n * 7919)
                cache_draws = max(n_draws, 200)
                g_draws = [_raw_cloud_scalars(_sample_spherical_gaussian(corpus_null_model, n, cache_rng)) for _ in range(cache_draws)]
                stats = {}
                for k in raw["cloud"]:
                    arr = np.asarray([d[k] for d in g_draws if d[k] is not None], dtype=np.float64)
                    stats[k] = (float(arr.mean()), float(arr.std(ddof=1))) if len(arr) >= 2 else (None, None)
                cloud_null_cache[n] = stats
            cloud_z = {}
            for k, obs in raw["cloud"].items():
                mu, sd = cloud_null_cache[n][k]
                if obs is None or mu is None or sd is None:
                    cloud_z[k] = {"raw": float(obs) if obs is not None else None, "null_mean": mu, "null_std": sd, "z": None}
                else:
                    z = float((obs - mu) / sd) if sd > 1e-12 else None
                    cloud_z[k] = {"raw": float(obs), "null_mean": mu, "null_std": sd, "z": z}
        else:
            gauss_draws = []
            for _ in range(n_draws):
                sample = _sample_spherical_gaussian(corpus_null_model, n, rng)
                gauss_draws.append(_raw_cloud_scalars(sample))
            cloud_z = _summarize_null(raw["cloud"], gauss_draws)
    else:
        cloud_z = {k: {"raw": float(v), "null_mean": None, "null_std": None, "z": None} for k, v in raw["cloud"].items()}

    return {
        "schema_version": "1.0",
        "units": int(n),
        "dimension": int(dim),
        "n_draws": int(n_draws),
        "seed": int(seed),
        "cloud_null_type": "corpus_spherical_projected_gaussian" if corpus_null_model is not None else "none",
        "trajectory_null_type": "within_document_frozen_permutation",
        "cloud": cloud_z,
        "trajectory": trajectory_z,
    }


def cross_fitted_procrustes_residual(train_left, train_right, test_left, test_right, ridge=1e-2):
    """Train-only ridge linear alignment evaluated strictly on held-out test vectors.

    Never fits on test documents or test source families. Returns mean L2 residual and
    mean cosine similarity between mapped test_left and unit-normalized test_right.
    """
    x_tr = _as_unit_matrix(train_left, "train_left")
    y_tr = _as_unit_matrix(train_right, "train_right")
    x_te = _as_unit_matrix(test_left, "test_left")
    y_te = _as_unit_matrix(test_right, "test_right")
    require(x_tr.shape[0] == y_tr.shape[0], "train row count mismatch")
    require(x_te.shape[0] == y_te.shape[0], "test row count mismatch")
    require(x_tr.shape[1] == x_te.shape[1] and y_tr.shape[1] == y_te.shape[1], "train/test dimension mismatch")
    lam = float(ridge)
    require(lam > 0.0 and np.isfinite(lam), "ridge must be a positive finite scalar")

    x_mu = x_tr.mean(axis=0, keepdims=True)
    y_mu = y_tr.mean(axis=0, keepdims=True)
    xc_tr = x_tr - x_mu
    yc_tr = y_tr - y_mu
    xc_te = x_te - x_mu

    n_tr, d_in = xc_tr.shape
    if n_tr < d_in:
        # Dual ridge form: W = X^T (X X^T + lam I)^{-1} Y
        gram = xc_tr @ xc_tr.T + lam * np.eye(n_tr, dtype=np.float64)
        dual = np.linalg.solve(gram, yc_tr)
        pred = (xc_te @ xc_tr.T) @ dual + y_mu
    else:
        cov = xc_tr.T @ xc_tr + lam * np.eye(d_in, dtype=np.float64)
        w = np.linalg.solve(cov, xc_tr.T @ yc_tr)
        pred = xc_te @ w + y_mu

    pred_norms = np.linalg.norm(pred, axis=1, keepdims=True)
    safe_norms = np.where(pred_norms > 1e-12, pred_norms, 1.0)
    pred_unit = pred / safe_norms
    l2_res = np.linalg.norm(pred_unit - y_te, axis=1)
    cos_sim = np.clip(np.sum(pred_unit * y_te, axis=1), -1.0, 1.0)
    return {
        "n_train": int(n_tr),
        "n_test": int(x_te.shape[0]),
        "ridge": lam,
        "mean_l2_residual": float(l2_res.mean()),
        "std_l2_residual": float(l2_res.std()),
        "mean_cosine_alignment": float(cos_sim.mean()),
        "std_cosine_alignment": float(cos_sim.std()),
    }
