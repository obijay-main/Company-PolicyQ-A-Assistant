"""In-memory cosine-similarity index over section chunks."""

from typing import List, Tuple

import numpy as np

from . import config
from .chunking import Chunk, load_chunks
from .embeddings import encode


def _embed_text(chunk: Chunk) -> str:
    """Text used for retrieval (title + heading + body) — quotes come from `chunk.text`."""
    return f"{chunk.title} — {chunk.heading}\n{chunk.text}"


class Index:
    def __init__(self, chunks: List[Chunk], matrix: np.ndarray):
        self.chunks = chunks
        self.matrix = matrix  # (N, d), rows L2-normalized

    def search(self, query_vec: np.ndarray, k: int) -> List[Tuple[Chunk, float]]:
        if not self.chunks:
            return []
        # Vectors are normalized, so the dot product equals cosine similarity.
        sims = self.matrix @ query_vec
        k = min(k, len(self.chunks))
        order = np.argsort(-sims)[:k]
        return [(self.chunks[i], float(sims[i])) for i in order]


def build_index() -> Index:
    chunks = load_chunks(config.DOCS_DIR)
    if not chunks:
        raise RuntimeError(f"No policy documents found in {config.DOCS_DIR}")
    matrix = encode([_embed_text(c) for c in chunks])
    return Index(chunks, matrix)
