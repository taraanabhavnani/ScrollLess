"""Measure search quality: LLM-parsed hybrid search vs. plain semantic search.

Usage:  python evals/eval_search.py path/to/catalog.csv [--offline]
Add your own cases to evals/queries.json: each has a query and the titles that
SHOULD appear in the top-k. Report the printed hit-rate numbers on your resume.
"""
import argparse, json, sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scrollless_search import MovieSearch, SearchIntent, SentenceTransformerEmbedder


def hit_rate(search, cases, k, use_llm):
    hits = 0
    for c in cases:
        if use_llm:
            _, out = search.search(c["query"], k=k)
        else:
            out = search.search_intent(SearchIntent(semantic_query=c["query"]), k=k)
        got = {t.lower() for t in out["title"]}
        hits += any(t.lower() in got for t in c["relevant_titles"])
    return hits / len(cases)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("catalog_csv")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--queries", default=str(Path(__file__).with_name("queries.json")))
    args = ap.parse_args()

    cases = json.loads(Path(args.queries).read_text())
    search = MovieSearch(pd.read_csv(args.catalog_csv), SentenceTransformerEmbedder())
    base = hit_rate(search, cases, args.k, use_llm=False)
    full = hit_rate(search, cases, args.k, use_llm=True)
    print(f"{len(cases)} cases, hit@{args.k}")
    print(f"  semantic-only baseline : {base:.0%}")
    print(f"  filters + semantic     : {full:.0%}   (delta {full - base:+.0%})")


if __name__ == "__main__":
    main()
