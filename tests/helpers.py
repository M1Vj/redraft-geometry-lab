import hashlib
import numpy as np

def record(vectors=None):
    if vectors is None:
        vectors = [[1, 0, 0], [.9, .3, 0], [.4, .9, .1], [-.3, .7, .4], [-.8, -.1, .3]]
    n = len(vectors)
    return {"schema_version": "1.0", "document_id": "synthetic-path", "source_family": "synthetic-family", "text_sha256": hashlib.sha256(b"synthetic fixture; not extracted prose").hexdigest(), "text_length": n * 10,
            "sentences": [{"id": f"s{i}", "sha256": hashlib.sha256(f"synthetic-unit-{i}".encode()).hexdigest(), "start": i*10, "end": (i+1)*10} for i in range(n)],
            "vectors": np.asarray(vectors).tolist(), "provenance": {"encoder": "synthetic-vectors-no-model", "revision": "fixture-v1", "tokenizer_revision": "fixture-v1", "layer": "not-applicable", "pooling": "hand-constructed", "precision": "float64", "segmentation_revision": "synthetic-v1"},
            "coverage": {"expected_tokens": n, "covered_tokens": n, "truncated": False}}

def plan():
    return {"schema_version": "1.0", "source_sha256": "a"*64, "source_family": "synthetic-uncertainty", "source_length": 120, "discourse_order": ["c1"], "precedence_constraints": [], "rights_status": "synthetic", "detector_blind_review": True, "geometry_role": "measurement-only",
            "claims": [{"id": "c1", "proposition": "A synthetic treatment may reduce delay by approximately 2 percentage points; no causal conclusion is established.", "required": True, "source_span": [0, 120], "qualifiers": ["may", "approximately", "no causal conclusion"], "protected_literals": ["2 percentage points"]}],
            "arms": [{"id": name, "model": "unselected-research-model", "model_revision": "must-resolve-before-execution", "prompt_revision": prompt, "sampler_revision": "fixed-unselected", "max_calls_per_family": 1, "max_generated_tokens_per_family": 512} for name, prompt in [("baseline", "published-template"), ("preservation", "preservation-v1")]],
            "review_requirements": ["output_support", "required_source_coverage", "readability", "correction_burden"]}
