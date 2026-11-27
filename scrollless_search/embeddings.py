"""Embedding backends + an on-disk cache so the catalog is only embedded once."""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

log = logging.getLogger(__name__)


class Embedder(Protocol):
    name: str

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return an (n, d) float32 array of L2-normalised vectors."""


def _normalise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norms, 1e-12, None)


class SentenceTransformerEmbedder:
    """Local, free embeddings (no API key). Default model is small and fast on CPU."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.name = model_name
        self._model = SentenceTransformer(model_name)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return _normalise(self._model.encode(list(texts), show_progress_bar=False))


def cached_encode(embedder: Embedder, texts: Sequence[str], cache_dir: str | Path | None) -> np.ndarray:
    """Encode `texts`, reusing a cached .npy when the model + texts are unchanged."""
    if cache_dir is None:
        return embedder.encode(texts)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256((embedder.name + "\x00" + "\x00".join(texts)).encode()).hexdigest()[:16]
    path = cache_dir / f"emb_{key}.npy"
    if path.exists():
        log.info("Loaded cached embeddings from %s", path)
        return np.load(path)
    vecs = embedder.encode(texts)
    np.save(path, vecs)
    return vecs
