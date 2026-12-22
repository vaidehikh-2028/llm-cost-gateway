"""Turning text into embeddings: lists of numbers that capture meaning.

Two sentences that mean the same thing get vectors pointing in nearly the same
direction, even when the words differ. The cache compares those directions
(cosine similarity) to spot repeated questions.
"""

import hashlib
import re
import threading
from typing import Protocol

import numpy as np

DIMENSIONS = 384  # all-MiniLM-L6-v2 produces 384 numbers per sentence


class Embedder(Protocol):
    def embed(self, text: str) -> list[float]: ...


class SentenceTransformerEmbedder:
    """The real embedder: a small, free model that runs on the gateway's own machine.

    The model (about 90 MB) downloads automatically the first time it is used.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def embed(self, text: str) -> list[float]:
        if self._model is None:  # load on first use, so the gateway starts quickly
            with self._lock:  # two requests arriving together must not load it twice
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    self._model = SentenceTransformer(self.model_name)
        vector = self._model.encode(text, normalize_embeddings=True)
        return vector.tolist()


class HashingEmbedder:
    """A tiny stand-in used in tests: no download, same output every time.

    It only matches shared words, not meaning, so it is for tests only.
    """

    def embed(self, text: str) -> list[float]:
        vector = np.zeros(DIMENSIONS)
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % DIMENSIONS
            vector[bucket] += 1.0
        norm = np.linalg.norm(vector)
        return (vector / norm if norm else vector).tolist()
