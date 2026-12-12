"""Thin sentence-transformers wrapper (lazy load, L2-normalized vectors)."""

from typing import List

import numpy as np

from . import config

_model = None


def get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(config.EMBED_MODEL)
    return _model


def encode(texts: List[str]) -> np.ndarray:
    """Return an (N, d) float32 matrix of L2-normalized embeddings."""
    model = get_model()
    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)
