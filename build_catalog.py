"""Build catalog.csv from the TMDB API (columns: title, overview, genres, year, runtime, language).

    export TMDB_API_KEY=...            # v3 API key from themoviedb.org
    python build_catalog.py --pages 25 --with-runtime
~20 movies per page; --with-runtime makes one extra call per movie (slower, enables the runtime filter).
"""
import argparse, logging, os, sys, time
from typing import Any

import pandas as pd
import requests

BASE = "https://api.themoviedb.org/3"
log = logging.getLogger("build_catalog")


def _get(session, path: str, api_key: str, retries: int = 3, **params) -> dict[str, Any]:
    for attempt in range(retries):
        try:
            r = session.get(f"{BASE}{path}", params={"api_key": api_key, **params}, timeout=15)
            if r.status_code == 429:  # rate limited: back off and retry
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as exc:
            log.warning("TMDB %s failed (%s), attempt %d/%d", path, exc, attempt + 1, retries)
            time.sleep(1)
    return {}


def fetch_catalog(session, api_key: str, pages: int = 10, with_runtime: bool = False) -> pd.DataFrame:
    genre_map = {g["id"]: g["name"] for g in _get(session, "/genre/movie/list", api_key).get("genres", [])}
    rows, seen = [], set()
    for page in range(1, pages + 1):
        data = _get(session, "/discover/movie", api_key, sort_by="vote_count.desc", page=page)
        for m in data.get("results", []):
            if m.get("id") in seen or not m.get("overview") or not m.get("title"):
                continue  # skip duplicates and movies with nothing to embed
            seen.add(m["id"])
            date = m.get("release_date") or ""
            runtime = None
            if with_runtime:
                runtime = _get(session, f"/movie/{m['id']}", api_key).get("runtime") or None
            rows.append({
                "title": m["title"],
                "overview": m["overview"],
                "genres": "|".join(genre_map.get(i, "") for i in m.get("genre_ids", []) if i in genre_map),
                "year": int(date[:4]) if date[:4].isdigit() else None,
                "runtime": runtime,
                "language": m.get("original_language"),
            })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=10)
    ap.add_argument("--with-runtime", action="store_true")
    ap.add_argument("--out", default="catalog.csv")
    args = ap.parse_args()
    key = os.getenv("TMDB_API_KEY")
    if not key:
        sys.exit("Set TMDB_API_KEY first (never hardcode it or commit it).")
    with requests.Session() as s:
        df = fetch_catalog(s, key, args.pages, args.with_runtime)
    if df.empty:
        sys.exit("No movies fetched. Check your API key and network.")
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} movies to {args.out}")


if __name__ == "__main__":
    main()
