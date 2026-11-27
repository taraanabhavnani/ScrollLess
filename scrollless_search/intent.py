"""Structured representation of what the user asked for.

The LLM fills this in via tool use; everything downstream (filtering, ranking)
only ever sees this validated object, never raw model text.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

# JSON schema handed to the LLM as a tool's input_schema (structured output).
INTENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "semantic_query": {
            "type": "string",
            "description": "Plot/mood/theme description to match by meaning, e.g. "
                           "'slow-burn psychological thriller with an unreliable narrator'. "
                           "Strip out anything already captured by the other fields.",
        },
        "genres": {"type": "array", "items": {"type": "string"},
                   "description": "Genres the user wants (TMDB names, e.g. 'Thriller', 'Comedy')."},
        "exclude_genres": {"type": "array", "items": {"type": "string"},
                           "description": "Genres the user explicitly does not want."},
        "year_min": {"type": ["integer", "null"], "description": "Earliest release year, if stated."},
        "year_max": {"type": ["integer", "null"], "description": "Latest release year, if stated."},
        "max_runtime": {"type": ["integer", "null"], "description": "Max runtime in minutes, if stated."},
        "language": {"type": ["string", "null"],
                     "description": "ISO 639-1 code of the original language (e.g. 'en', 'hi'), if stated."},
        "similar_to": {"type": ["string", "null"],
                       "description": "A title the user wants results similar to, if they named one."},
    },
    "required": ["semantic_query"],
}


@dataclass
class SearchIntent:
    semantic_query: str
    genres: list[str] = field(default_factory=list)
    exclude_genres: list[str] = field(default_factory=list)
    year_min: Optional[int] = None
    year_max: Optional[int] = None
    max_runtime: Optional[int] = None
    language: Optional[str] = None
    similar_to: Optional[str] = None

    @classmethod
    def from_tool_input(cls, raw: dict[str, Any], fallback_query: str) -> "SearchIntent":
        """Validate untrusted model output. Bad fields are dropped, not trusted."""
        def _int(v):
            try:
                return int(v) if v is not None else None
            except (TypeError, ValueError):
                return None

        def _strs(v):
            return [str(x).strip() for x in v if str(x).strip()] if isinstance(v, list) else []

        sem = raw.get("semantic_query")
        sem = sem.strip() if isinstance(sem, str) and sem.strip() else fallback_query
        lang = raw.get("language")
        sim = raw.get("similar_to")
        return cls(
            semantic_query=sem,
            genres=_strs(raw.get("genres")),
            exclude_genres=_strs(raw.get("exclude_genres")),
            year_min=_int(raw.get("year_min")),
            year_max=_int(raw.get("year_max")),
            max_runtime=_int(raw.get("max_runtime")),
            language=lang.strip().lower() if isinstance(lang, str) and lang.strip() else None,
            similar_to=sim.strip() if isinstance(sim, str) and sim.strip() else None,
        )
