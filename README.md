# ScrollLess: natural-language movie search

Describe a movie in plain language. An LLM (Groq's free tier by default, via forced tool/function calling; Anthropic also supported) turns the request into
structured filters (genre, year, runtime, language, "similar to X"); the remaining meaning is
matched against the catalog with sentence embeddings.

```
"funny Hindi movie after 2015 under 2 hours"
   -> Claude tool call -> {genres:[Comedy], language:hi, year_min:2016, max_runtime:120, semantic_query:"funny"}
   -> hard filters -> cosine ranking over cached embeddings -> top-k
```

## Design notes
- **Personalisation:** optional taste vector from your Netflix history blended into the ranking; watched titles are hidden.
- **Structured output via tool use**, validated in `SearchIntent.from_tool_input`; bad model output is dropped, not trusted.
- **Free by default:** TMDB, local sentence-transformers embeddings, and Groq's free tier. With no LLM key (or if the call fails) a rule-based parser extracts the filters, so it still works.
- **Embedding cache** keyed on model + catalog text, so the index is built once.
- **Evals:** `evals/eval_search.py` compares the hybrid pipeline against a semantic-only baseline.

## Run
```
pip install -r requirements.txt
cp .env.example .env               # then put your TMDB key (and a free Groq key) in .env
python -m pytest                    # offline tests, no API key needed
streamlit run app.py                # first run: click 'Build catalog' in the search tab
docker build -t scrollless . && docker run -p 8501:8501 --env-file .env scrollless
```
