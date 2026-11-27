import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_catalog import fetch_catalog


class FakeSession:
    def __init__(self):
        self.paths = []

    def get(self, url, params=None, timeout=None):
        path = url.split("/3", 1)[1]
        self.paths.append(path)
        if path == "/genre/movie/list":
            body = {"genres": [{"id": 1, "name": "Comedy"}, {"id": 2, "name": "Drama"}]}
        elif path == "/discover/movie":
            body = {"results": [
                {"id": 10, "title": "A", "overview": "funny", "genre_ids": [1, 2], "release_date": "2020-05-01", "original_language": "en"},
                {"id": 10, "title": "A", "overview": "funny", "genre_ids": [1], "release_date": "2020-05-01", "original_language": "en"},
                {"id": 11, "title": "B", "overview": "", "genre_ids": [1], "release_date": "2021-01-01", "original_language": "hi"},
                {"id": 12, "title": "C", "overview": "sad", "genre_ids": [2], "release_date": "", "original_language": "hi"},
            ]} if params["page"] == 1 else {"results": []}
        else:
            body = {"runtime": 101}
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: body)


def test_catalog_shape_dedup_and_skips():
    df = fetch_catalog(FakeSession(), "k", pages=2)
    assert list(df["title"]) == ["A", "C"]            # duplicate and empty-overview rows dropped
    assert df.loc[0, "genres"] == "Comedy|Drama" and df.loc[0, "year"] == 2020
    assert df.loc[1, "year"] is None or df["year"].isna().iloc[1]


def test_runtime_only_fetched_when_requested():
    s = FakeSession()
    fetch_catalog(s, "k", pages=1)
    assert not any(p.startswith("/movie/") for p in s.paths)
    df = fetch_catalog(FakeSession(), "k", pages=1, with_runtime=True)
    assert set(df["runtime"]) == {101}
