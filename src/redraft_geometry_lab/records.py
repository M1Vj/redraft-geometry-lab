"""Strict input contract for fully covered, ordered sentence embeddings.

Hashes are declared provenance, not proof of authentic extraction. This module
cannot verify a text digest without text and does not claim to do so.
"""
from dataclasses import dataclass
import re
import numpy as np

class ValidationError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ValidationError(message)


def integer(value, name, minimum=0):
    require(type(value) is int and value >= minimum, f"{name} must be an integer >= {minimum}")
    return value


def nonempty(value, name):
    require(isinstance(value, str) and bool(value.strip()), f"{name} must be a nonempty string")
    return value


def digest(value, name):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None, f"{name} must be a lowercase SHA-256")
    return value


@dataclass(frozen=True)
class EmbeddingRecord:
    document_id: str
    source_family: str
    text_sha256: str
    sentence_ids: tuple
    sentence_hashes: tuple
    spans: tuple
    vectors: np.ndarray
    provenance: dict
    text_length: int
    coverage: dict

    def revalidated(self):
        """Defend public API against direct construction or dataclasses.replace."""
        require(isinstance(self.vectors, np.ndarray) and self.vectors.ndim == 2, "invalid record matrix")
        require(2 <= self.vectors.shape[0] <= 1024 and 2 <= self.vectors.shape[1] <= 8192, "record matrix outside resource bounds")
        require(all(isinstance(value, (tuple, list)) for value in (self.sentence_ids, self.sentence_hashes, self.spans)), "record metadata must be sequences")
        require(all(isinstance(span, (tuple, list)) and len(span) == 2 for span in self.spans), "record spans must be pairs")
        require(len(self.sentence_ids) == len(self.sentence_hashes) == len(self.spans) == len(self.vectors), "record row metadata mismatch")
        return self.from_dict({"schema_version": "1.0", "document_id": self.document_id, "source_family": self.source_family, "text_sha256": self.text_sha256, "text_length": self.text_length, "sentences": [{"id": i, "sha256": h, "start": span[0], "end": span[1]} for i,h,span in zip(self.sentence_ids,self.sentence_hashes,self.spans)], "vectors": self.vectors.tolist(), "provenance": self.provenance, "coverage": self.coverage})

    @classmethod
    def from_dict(cls, data):
        require(isinstance(data, dict), "record must be an object")
        require(data.get("schema_version") == "1.0", "unsupported schema_version")
        for key in ("document_id", "source_family", "text_sha256", "text_length", "sentences", "vectors", "provenance", "coverage"):
            require(key in data, f"missing {key}")
        doc = nonempty(data["document_id"], "document_id")
        family = nonempty(data["source_family"], "source_family")
        sha = digest(data["text_sha256"], "text_sha256")
        length = integer(data["text_length"], "text_length", 1)
        p = data["provenance"]
        require(isinstance(p, dict), "provenance must be an object")
        allowed_provenance = ("encoder", "revision", "tokenizer_revision", "layer", "pooling", "precision", "segmentation_revision")
        require(set(p) == set(allowed_provenance), "provenance must contain only the documented metadata fields")
        for key in allowed_provenance:
            nonempty(p.get(key), f"provenance.{key}")
        require(p["revision"] not in ("main", "latest", "master"), "encoder revision must be pinned, not a moving branch")
        require(p["tokenizer_revision"] not in ("main", "latest", "master"), "tokenizer revision must be pinned")
        coverage = data["coverage"]
        require(isinstance(coverage, dict), "coverage must be an object")
        require(coverage.get("truncated") is False, "truncated must be explicitly false")
        expected = integer(coverage.get("expected_tokens"), "expected_tokens", 1)
        covered = integer(coverage.get("covered_tokens"), "covered_tokens", 1)
        require(expected == covered, "token coverage is incomplete")
        rows = data["sentences"]
        require(isinstance(rows, list) and 2 <= len(rows) <= 1024, "between two and 1024 sentence units required")
        ids, hashes, spans, end = [], [], [], 0
        for row in rows:
            require(isinstance(row, dict), "sentence must be an object")
            ids.append(nonempty(row.get("id"), "sentence.id"))
            hashes.append(digest(row.get("sha256"), "sentence.sha256"))
            start = integer(row.get("start"), "sentence.start")
            stop = integer(row.get("end"), "sentence.end", 1)
            require(start == end and stop > start, "sentence spans must form contiguous, nonempty full coverage")
            spans.append((start, stop))
            end = stop
        require(end == length, "sentence spans must cover text_length exactly")
        require(len(set(ids)) == len(ids), "sentence IDs must be unique")
        raw = data["vectors"]
        require(isinstance(raw, list) and all(isinstance(r, list) for r in raw), "vectors must be a matrix")
        require(len(raw) == len(rows) and all(2 <= len(r) <= 8192 for r in raw), "embedding matrix dimensions outside bounds")
        require(all(type(v) in (int, float) for r in raw for v in r), "embedding values must be numbers, not booleans or strings")
        try:
            v = np.array(raw, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValidationError("invalid embedding matrix") from exc
        require(v.ndim == 2 and v.shape[0] == len(rows) and 2 <= v.shape[1] <= 8192, "embedding matrix shape does not match sentence units or exceeds 8192 dimensions")
        require(bool(np.isfinite(v).all()), "embedding values must be finite")
        scale = np.max(np.abs(v), axis=1)
        require(bool((scale > 0).all()), "zero embedding rows are forbidden; missing coverage is not a zero vector")
        # Normalize after scaling to avoid overflow even for finite large values.
        scaled = v / scale[:, None]
        unit = scaled / np.linalg.norm(scaled, axis=1)[:, None]
        unit.setflags(write=False)
        return cls(doc, family, sha, tuple(ids), tuple(hashes), tuple(spans), unit, dict(p), length, dict(coverage))
