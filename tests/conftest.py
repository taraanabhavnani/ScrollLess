import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import HashingVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class HashEmbedder:
    """Offline stand-in for the real embedding model (stateless, deterministic)."""
    name = "test-hash"

    def __init__(self):
        self.v = HashingVectorizer(n_features=512, alternate_sign=False, norm="l2", stop_words="english")

    def encode(self, texts):
        return self.v.transform(list(texts)).toarray().astype(np.float32)


class FakeLLM:
    """Mimics anthropic.Anthropic().messages.create returning a forced tool call."""
    def __init__(self, tool_input=None, raises=None):
        self.tool_input, self.raises, self.calls = tool_input, raises, []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.raises:
            raise self.raises
        block = SimpleNamespace(type="tool_use", name=kwargs["tool_choice"]["name"], input=self.tool_input)
        return SimpleNamespace(content=[block])


@pytest.fixture
def catalog():
    return pd.DataFrame([
        {"title": "Night Signal", "overview": "A detective hunts a killer in a dark slow-burn psychological thriller.",
         "genres": "Thriller|Crime", "year": 2019, "runtime": 118, "language": "en"},
        {"title": "Laugh Track", "overview": "Two roommates start a stand-up comedy act, hilarious and light-hearted.",
         "genres": "Comedy", "year": 2022, "runtime": 95, "language": "en"},
        {"title": "Rang Mahal", "overview": "A family drama and romance set in a Jaipur palace.",
         "genres": "Drama|Romance", "year": 2015, "runtime": 150, "language": "hi"},
        {"title": "Deep Orbit", "overview": "Astronauts fight to survive when their space station loses power.",
         "genres": "Science Fiction|Thriller", "year": 2021, "runtime": 130, "language": "en"},
        {"title": "Cold Case Café", "overview": "A cozy comedy mystery about a café owner who solves crimes.",
         "genres": "Comedy|Mystery|Crime", "year": 2023, "runtime": 100, "language": "en"},
    ])


@pytest.fixture
def embedder():
    return HashEmbedder()


class FakeGroq:
    """Mimics groq.Groq().chat.completions.create returning a forced function call."""
    def __init__(self, arguments=None, raises=None):
        import json
        self.arguments, self.raises, self.calls = json.dumps(arguments) if arguments is not None else None, raises, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.raises:
            raise self.raises
        fn = SimpleNamespace(name=kwargs["tool_choice"]["function"]["name"], arguments=self.arguments)
        msg = SimpleNamespace(tool_calls=[SimpleNamespace(function=fn)])
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])
