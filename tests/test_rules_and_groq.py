from conftest import FakeGroq
from scrollless_search import parse_query
from scrollless_search.rules import heuristic_intent


def test_rules_extract_filters():
    i = heuristic_intent("a funny Hindi movie after 2015 under 2 hours")
    assert i.genres == ["Comedy"] and i.language == "hi"
    assert i.year_min == 2016 and i.max_runtime == 120


def test_rules_minutes_negation_and_decade():
    i = heuristic_intent("thriller not horror, under 90 minutes, from the 90s")
    assert i.genres == ["Thriller"] and i.exclude_genres == ["Horror"]
    assert i.max_runtime == 90 and (i.year_min, i.year_max) == (1990, 1999)


def test_rules_before_and_since():
    i = heuristic_intent("sci-fi before 2000")
    assert i.genres == ["Science Fiction"] and i.year_max == 1999
    assert heuristic_intent("drama since 2010").year_min == 2010


def test_rules_plain_query_has_no_filters():
    i = heuristic_intent("space survival movie")
    assert i.genres == [] and i.year_min is None and i.semantic_query == "space survival movie"


def test_groq_tool_call_is_parsed():
    llm = FakeGroq({"semantic_query": "dark", "genres": ["Thriller"], "max_runtime": 110})
    i = parse_query("dark thriller under 110 minutes", client=llm)
    assert i.genres == ["Thriller"] and i.max_runtime == 110
    call = llm.calls[0]
    assert call["tool_choice"]["function"]["name"] == "extract_search_intent"
    assert call["tools"][0]["function"]["parameters"]["required"] == ["semantic_query"]


def test_groq_failure_falls_back_to_rules():
    i = parse_query("funny movie after 2015", client=FakeGroq(raises=RuntimeError("rate limit")))
    assert i.genres == ["Comedy"] and i.year_min == 2016   # rules still extract filters, free


def test_groq_malformed_json_falls_back_to_rules():
    llm = FakeGroq()
    llm.arguments = "{not json"
    assert parse_query("scary hindi film", client=llm).language == "hi"


def test_no_keys_uses_rules(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert parse_query("korean romance before 2010").language == "ko"
