"""Hybrid search: hard filters from the parsed intent, then embedding ranking."""
from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd

from .embeddings import Embedder, cached_encode
from .intent import SearchIntent
from .parser import parse_query

log = logging.getLogger(__name__)
REQUIRED_COLUMNS = ["title", "overview"]


def _genre_set(value: Any) -> set[str]:
    if isinstance(value, (list, tuple, set)):
        return {str(g).strip().lower() for g in value}
    if isinstance(value, str):
        return {g.strip().lower() for g in value.replace("|", ",").split(",") if g.strip()}
    return set()


class MovieSearch:
    """
    catalog columns: title, overview (required); genres, year, runtime, language (optional).
    `genres` may be a list or a "Action|Thriller" / "Action, Thriller" string.
    """

    def __init__(self, catalog: pd.DataFrame, embedder: Embedder,
                 llm_client: Any = None, cache_dir: Optional[str] = ".cache"):
        missing = [c for c in REQUIRED_COLUMNS if c not in catalog.columns]
        if missing:
            raise ValueError(f"catalog is missing required columns: {missing}")
        self.catalog = catalog.reset_index(drop=True).copy()
        self.catalog["overview"] = self.catalog["overview"].fillna("")
        self.embedder = embedder
        self.llm_client = llm_client
        self._genres = [_genre_set(g) for g in self.catalog.get("genres", [""] * len(self.catalog))]
        docs = [f"{t}. {o}" for t, o in zip(self.catalog["title"], self.catalog["overview"])]
        self._vectors = cached_encode(embedder, docs, cache_dir)

    # -- filtering -----------------------------------------------------------
    def _mask(self, intent: SearchIntent) -> np.ndarray:
        df, n = self.catalog, len(self.catalog)
        mask = np.ones(n, dtype=bool)
        want = {g.lower() for g in intent.genres}
        avoid = {g.lower() for g in intent.exclude_genres}
        if want:
            mask &= np.array([bool(want & g) for g in self._genres])
        if avoid:
            mask &= np.array([not (avoid & g) for g in self._genres])
        if intent.year_min is not None and "year" in df:
            mask &= (df["year"].fillna(-1) >= intent.year_min).to_numpy()
        if intent.year_max is not None and "year" in df:
            mask &= (df["year"].fillna(10**6) <= intent.year_max).to_numpy()
        if intent.max_runtime is not None and "runtime" in df:
            mask &= (df["runtime"].fillna(10**6) <= intent.max_runtime).to_numpy()
        if intent.language and "language" in df:
            mask &= (df["language"].fillna("").str.lower() == intent.language).to_numpy()
        return mask

    def _similar_to_vector(self, title: str) -> Optional[np.ndarray]:
        hits = self.catalog.index[self.catalog["title"].str.lower() == title.lower()]
        return self._vectors[hits[0]] if len(hits) else None

    # -- public API ----------------------------------------------------------
    def profile_from_titles(self, titles) -> Optional[np.ndarray]:
        """Taste vector = mean embedding of the catalog movies the user already watched.
        Returns None when none of the titles are in the catalog."""
        wanted = {str(t).lower().strip() for t in titles}
        names = self.catalog["title"].str.lower().str.strip()
        idx = [i for i, n in enumerate(names) if n in wanted]
        if not idx:
            return None
        v = self._vectors[idx].mean(axis=0)
        return v / max(np.linalg.norm(v), 1e-12)

    def search(self, query: str, k: int = 10, profile: Optional[np.ndarray] = None,
               profile_weight: float = 0.25, exclude_titles=()) -> tuple[SearchIntent, pd.DataFrame]:
        intent = parse_query(query, client=self.llm_client)
        return intent, self.search_intent(intent, k, profile, profile_weight, exclude_titles)

    def search_intent(self, intent: SearchIntent, k: int = 10, profile: Optional[np.ndarray] = None,
                      profile_weight: float = 0.25, exclude_titles=()) -> pd.DataFrame:
        mask = self._mask(intent)
        if not mask.any():
            return self.catalog.iloc[0:0].assign(score=[])
        q = self.embedder.encode([intent.semantic_query or " "])[0]
        if intent.similar_to:
            ref = self._similar_to_vector(intent.similar_to)
            if ref is not None:
                q = q + ref  # blend the text query with the reference movie
                q = q / max(np.linalg.norm(q), 1e-12)
        scores = self._vectors @ q
        if profile is not None:  # personalisation: blend the query match with the user's taste
            scores = (1 - profile_weight) * scores + profile_weight * (self._vectors @ profile)
        scores = np.where(mask, scores, -np.inf)
        if exclude_titles:
            skip = {str(x).lower().strip() for x in exclude_titles}
            scores[self.catalog["title"].str.lower().str.strip().isin(skip).to_numpy()] = -np.inf
        if intent.similar_to:  # don't recommend the reference title itself
            scores[self.catalog["title"].str.lower().to_numpy() == intent.similar_to.lower()] = -np.inf
        order = np.argsort(-scores)[:k]
        order = [i for i in order if np.isfinite(scores[i])]
        out = self.catalog.iloc[order].copy()
        out["score"] = scores[order]
        return out
