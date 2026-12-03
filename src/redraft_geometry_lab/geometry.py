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
