"""Free, offline fallback: extract filters from a query with plain rules (no LLM, no API key)."""
from __future__ import annotations

import re

from .intent import SearchIntent

GENRES = ["Action", "Adventure", "Animation", "Comedy", "Crime", "Documentary", "Drama", "Family",
          "Fantasy", "History", "Horror", "Music", "Mystery", "Romance", "Science Fiction",
          "Thriller", "War", "Western"]
GENRE_WORDS = {g.lower(): g for g in GENRES}
GENRE_WORDS.update({"funny": "Comedy", "hilarious": "Comedy", "scary": "Horror", "sci-fi": "Science Fiction",
                    "scifi": "Science Fiction", "romantic": "Romance", "cartoon": "Animation",
                    "suspense": "Thriller", "detective": "Crime"})
LANGS = {"hindi": "hi", "english": "en", "korean": "ko", "japanese": "ja", "french": "fr", "spanish": "es",
         "tamil": "ta", "telugu": "te", "german": "de", "italian": "it", "malayalam": "ml", "bengali": "bn"}


def _genre_for(word: str):
    return GENRE_WORDS.get(word.lower())


def heuristic_intent(query: str) -> SearchIntent:
    q = query.lower()
    intent = SearchIntent(semantic_query=query.strip())

    # negations first ("not horror", "without comedy"), so they don't count as wanted genres
    excluded = set()
    for m in re.finditer(r"\b(?:not|no|without|except|avoid)\s+(?:too\s+|any\s+)?([a-z\-]+)", q):
        g = _genre_for(m.group(1))
        if g:
            excluded.add(g)
    wanted = []
    for word in re.findall(r"[a-z\-]+", q):
        g = _genre_for(word)
        if g and g not in excluded and g not in wanted:
            wanted.append(g)
    # two-word genre
    if "science fiction" in q and "Science Fiction" not in wanted and "Science Fiction" not in excluded:
        wanted.append("Science Fiction")
    intent.genres, intent.exclude_genres = wanted, sorted(excluded)

    for name, code in LANGS.items():
        if re.search(rf"\b{name}\b", q):
            intent.language = code
            break

    if m := re.search(r"\b(?:after|since)\s+((?:19|20)\d\d)", q):
        intent.year_min = int(m.group(1)) + (1 if "after" in m.group(0) else 0)
    if m := re.search(r"\bbefore\s+((?:19|20)\d\d)", q):
        intent.year_max = int(m.group(1)) - 1
    if m := re.search(r"\b((?:19|20)\d)0s\b", q):          # "the 1990s" / "2010s"
        intent.year_min, intent.year_max = int(m.group(1)) * 10, int(m.group(1)) * 10 + 9
    elif m := re.search(r"\b(?:in )?the (\d)0s\b", q):       # "the 90s"
        d = int(m.group(1)) * 10
        base = 1900 if d >= 30 else 2000
        intent.year_min, intent.year_max = base + d, base + d + 9

    if m := re.search(r"\b(?:under|less than|shorter than|below|within)\s+(\d+(?:\.\d+)?)\s*(hours?|hrs?|h|minutes?|mins?|m)\b", q):
        n, unit = float(m.group(1)), m.group(2)
        intent.max_runtime = int(n * 60) if unit.startswith("h") else int(n)
    return intent
