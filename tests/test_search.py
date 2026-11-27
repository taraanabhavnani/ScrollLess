import pandas as pd
import pytest

from conftest import FakeLLM
from scrollless_search import MovieSearch, SearchIntent, parse_query


def make(catalog, embedder, llm=None, tmp_path=None):
    return MovieSearch(catalog, embedder, llm_client=llm, cache_dir=str(tmp_path) if tmp_path else None)


def test_parse_query_uses_forced_tool_call():
    llm = FakeLLM({"semantic_query": "dark thriller", "genres": ["Thriller"], "year_min": 2018})
    intent = parse_query("dark thriller after 2018", client=llm)
    assert intent.genres == ["Thriller"] and intent.year_min == 2018
    call = llm.calls[0]
    assert call["tool_choice"] == {"type": "tool", "name": "extract_search_intent"}
    assert call["tools"][0]["input_schema"]["required"] == ["semantic_query"]


def test_parse_query_validates_bad_model_output():
    llm = FakeLLM({"semantic_query": "", "year_min": "not-a-year", "genres": "Thriller", "max_runtime": None})
    intent = parse_query("something good", client=llm)
    assert intent.semantic_query == "something good"   # falls back to raw query
    assert intent.year_min is None and intent.genres == []  # junk dropped, not trusted


def test_parse_query_falls_back_when_llm_fails():
    intent = parse_query("space survival movie", client=FakeLLM(raises=RuntimeError("rate limited")))
    assert intent == SearchIntent(semantic_query="space survival movie")


def test_empty_query_makes_no_llm_call():
    llm = FakeLLM({"semantic_query": "x"})
    assert parse_query("   ", client=llm).semantic_query == "" and llm.calls == []


def test_filters_are_hard_constraints(catalog, embedder):
    s = make(catalog, embedder)
    out = s.search_intent(SearchIntent("funny movie", genres=["Comedy"], year_min=2023))
    assert list(out["title"]) == ["Cold Case Café"]


def test_exclude_genre_and_runtime(catalog, embedder):
    s = make(catalog, embedder)
    out = s.search_intent(SearchIntent("mystery crime", exclude_genres=["Comedy"], max_runtime=120))
    assert list(out["title"]) == ["Night Signal"]


def test_language_filter(catalog, embedder):
    out = make(catalog, embedder).search_intent(SearchIntent("family drama", language="hi"))
    assert list(out["title"]) == ["Rang Mahal"]


def test_semantic_ranking_orders_by_meaning(catalog, embedder):
    out = make(catalog, embedder).search_intent(SearchIntent("astronauts space station survive"), k=3)
    assert out.iloc[0]["title"] == "Deep Orbit"
    assert out["score"].is_monotonic_decreasing


def test_similar_to_excludes_reference_title(catalog, embedder):
    out = make(catalog, embedder).search_intent(SearchIntent("comedy", similar_to="Laugh Track"))
    assert "Laugh Track" not in set(out["title"])


def test_no_match_returns_empty_frame(catalog, embedder):
    out = make(catalog, embedder).search_intent(SearchIntent("x", genres=["Western"]))
    assert out.empty


def test_end_to_end_search(catalog, embedder):
    llm = FakeLLM({"semantic_query": "slow-burn detective psychological", "genres": ["Thriller"], "max_runtime": 125})
    intent, out = make(catalog, embedder, llm).search("a slow-burn detective thriller under 2 hours")
    assert out.iloc[0]["title"] == "Night Signal" and intent.max_runtime == 125


def test_embedding_cache_reused(catalog, embedder, tmp_path):
    make(catalog, embedder, tmp_path=tmp_path)
    assert len(list(tmp_path.glob("emb_*.npy"))) == 1
    make(catalog, embedder, tmp_path=tmp_path)
    assert len(list(tmp_path.glob("emb_*.npy"))) == 1  # same key -> reused


def test_missing_columns_raises(embedder):
    with pytest.raises(ValueError):
        MovieSearch(pd.DataFrame({"title": ["a"]}), embedder)


def test_profile_from_titles_and_personalisation(catalog, embedder):
    s = make(catalog, embedder)
    assert s.profile_from_titles(["not in catalog"]) is None
    profile = s.profile_from_titles(["Laugh Track"])          # user watched a comedy
    assert profile is not None and abs((profile ** 2).sum() - 1) < 1e-5
    intent = SearchIntent("a movie about a café and a stand-up act")
    plain = s.search_intent(intent, k=5)
    boosted = s.search_intent(intent, k=5, profile=profile, profile_weight=0.9)
    assert boosted.iloc[0]["title"] == "Laugh Track"           # strong taste weight pulls it up
    assert plain["score"].iloc[0] != boosted["score"].iloc[0]


def test_exclude_titles_hides_already_watched(catalog, embedder):
    out = make(catalog, embedder).search_intent(SearchIntent("comedy"), k=5, exclude_titles=["laugh track "])
    assert "Laugh Track" not in set(out["title"])
