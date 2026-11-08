"""Research measurements, not a human/AI classifier or a trained rewriter."""
from .geometry import analyze, compare_spaces
from .records import EmbeddingRecord, ValidationError
from .evaluation import family_split, paired_family_bootstrap

__all__ = ["analyze", "compare_spaces", "EmbeddingRecord", "ValidationError", "family_split", "paired_family_bootstrap"]
