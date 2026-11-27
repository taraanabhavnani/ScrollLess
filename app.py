import os

import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from tmdbv3api import TMDb, Movie, TV

from build_catalog import fetch_catalog
from scrollless_search import MovieSearch, SentenceTransformerEmbedder

# ==========================================================
# 1. SETUP & SECURITY
# ==========================================================
load_dotenv()
API_KEY = os.getenv("TMDB_API_KEY")
CATALOG_PATH = "catalog.csv"

tmdb = TMDb()
tmdb.api_key = API_KEY

movie_api = Movie()
tv_api = TV()

st.set_page_config(page_title="ScrollLess", page_icon="🎬")
st.title("🎬 ScrollLess")

# ==========================================================
# 2. CACHE ANALYTICS STATE
# ==========================================================
for _key, _default in [
    ("movie_hits", 0), ("movie_misses", 0), ("tv_hits", 0), ("tv_misses", 0),
    ("movie_cache_keys", set()), ("tv_cache_keys", set()),
]:
    if _key not in st.session_state:
        st.session_state[_key] = _default


# ==========================================================
# 3. CACHED API CALLS
# ==========================================================
@st.cache_data(show_spinner=False)
def search_movie(title):
    """Cached movie search."""
    try:
        return movie_api.search(title)
    except Exception as e:
        st.warning(f"TMDB movie search failed for '{title}': {e}")
        return []


@st.cache_data(show_spinner=False)
def search_tv(title):
    """Cached TV search."""
    try:
        return tv_api.search(title)
    except Exception as e:
        st.warning(f"TMDB TV search failed for '{title}': {e}")
        return []


# ==========================================================
# 4. TRACKED WRAPPERS FOR CACHE METRICS
# ==========================================================
def tracked_movie_search(title):
    key = title.lower().strip()
    if key in st.session_state.movie_cache_keys:
        st.session_state.movie_hits += 1
    else:
        st.session_state.movie_misses += 1
        st.session_state.movie_cache_keys.add(key)
    return search_movie(title)


def tracked_tv_search(title):
    key = title.lower().strip()
    if key in st.session_state.tv_cache_keys:
        st.session_state.tv_hits += 1
    else:
        st.session_state.tv_misses += 1
        st.session_state.tv_cache_keys.add(key)
    return search_tv(title)


# ==========================================================
# 5. TAB 1: MATCH SCORE (original ScrollLess feature)
# ==========================================================
def render_match_tab(history):
    if not history:
        st.info("Upload your Netflix viewing history CSV above to get a match score.")
        return

    target = st.text_input("What movie or show are you considering watching?")

    if target:
        all_results = []

        m_search = tracked_movie_search(target)
        if m_search:
            for m in m_search:
                all_results.append({
                    "title": getattr(m, "title", "Unknown"),
                    "overview": getattr(m, "overview", ""),
                    "popularity": getattr(m, "popularity", 0),
                    "type": "🎥 Movie",
                })

        t_search = tracked_tv_search(target)
        if t_search:
            for t in t_search:
                all_results.append({
                    "title": getattr(t, "name", "Unknown"),
                    "overview": getattr(t, "overview", ""),
                    "popularity": getattr(t, "popularity", 0),
                    "type": "📺 TV Show",
                })

        if all_results:
            all_results.sort(key=lambda x: x["popularity"], reverse=True)
            top_match = all_results[0]

            if top_match["overview"]:
                st.write(f"### {top_match['title']} ({top_match['type']})")
                st.info(top_match["overview"])

                with st.spinner("Analyzing match likelihood..."):
                    clean_history = [h.lower().strip() for h in history]
                    search_title_clean = top_match["title"].lower().strip()

                    if search_title_clean in clean_history:
                        final_percentage = 99.1
                        st.success("You've watched this before! It's a verified favorite.")
                    else:
                        history_texts = []
                        # Build taste profile from first 20 titles
                        for h_title in history[:20]:
                            h_res = tracked_movie_search(h_title)
                            if h_res:
                                for item in h_res:
                                    desc = getattr(item, "overview", "")
                                    if desc:
                                        history_texts.append(desc)
                                    break

                        if history_texts:
                            user_profile = " ".join(history_texts)
                            vectorizer = TfidfVectorizer(stop_words="english")
                            matrix = vectorizer.fit_transform([user_profile, top_match["overview"]])
                            raw_score = cosine_similarity(matrix[0:1], matrix[1:2])[0][0]
                            adjusted_score = (raw_score * 150) + 45
                            final_percentage = round(min(adjusted_score, 98.9), 1)
                        else:
                            final_percentage = 42.0

                    st.metric("🎯 ScrollLess Match Score", f"{final_percentage}%")
            else:
                st.error("Title found, but no description is available.")
        else:
            st.error("No results found. Try checking the spelling.")

    # ---- Cache analytics dashboard ----
    st.divider()
    st.subheader("⚡ Cache Analytics")
    total_hits = st.session_state.movie_hits + st.session_state.tv_hits
    total_misses = st.session_state.movie_misses + st.session_state.tv_misses
    total_requests = total_hits + total_misses
    hit_rate = (total_hits / total_requests) * 100 if total_requests > 0 else 0

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Cache Hits", total_hits)
    with col2:
        st.metric("Cache Misses", total_misses)
    with col3:
        st.metric("Hit Rate", f"{hit_rate:.1f}%")
    st.caption("Cache metrics track repeated TMDB searches served from Streamlit's cache.")


# ==========================================================
# 6. TAB 2: NATURAL-LANGUAGE SEARCH (LLM tool use + embeddings)
# ==========================================================
@st.cache_resource(show_spinner="Loading embedding model and indexing movies...")
def load_search():
    return MovieSearch(pd.read_csv(CATALOG_PATH), SentenceTransformerEmbedder(), cache_dir=".cache")


def render_search_tab(history):
    st.write("Describe what you feel like watching, e.g. *a funny Hindi movie after 2015 under 2 hours*.")

    if not os.path.exists(CATALOG_PATH):
        st.info("First-time setup: download a movie catalog from TMDB to search over.")
        with_runtime = st.checkbox("Include runtimes (enables 'under 2 hours'; slower, one extra call per movie)")
        if st.button("Build catalog (~500 movies)"):
            with st.spinner("Fetching movies from TMDB..."), requests.Session() as sess:
                df = fetch_catalog(sess, API_KEY, pages=25, with_runtime=with_runtime)
            if df.empty:
                st.error("Couldn't fetch movies. Check your TMDB key and connection.")
            else:
                df.to_csv(CATALOG_PATH, index=False)
                st.rerun()
        return

    if os.getenv("GROQ_API_KEY") or os.getenv("ANTHROPIC_API_KEY"):
        st.caption("Filters are extracted by an LLM (tool calling).")
    else:
        st.caption("No LLM key set: using free rule-based filter extraction. Add GROQ_API_KEY for LLM parsing.")

    query = st.text_input("What do you want to watch?", key="nl_query")
    personalise = bool(history) and st.checkbox("Personalise with my Netflix history", value=True)
    if not query:
        return

    search = load_search()
    profile = search.profile_from_titles(history) if personalise else None
    if personalise and profile is None:
        st.caption("None of your watched titles are in the catalog, so results aren't personalised.")
    intent, results = search.search(
        query, k=10, profile=profile, exclude_titles=history if personalise else ()
    )

    with st.expander("How I understood your request"):
        st.json({k: v for k, v in intent.__dict__.items() if v not in (None, [], "")})
    if results.empty:
        st.warning("Nothing matched those filters. Try loosening them.")
    for _, r in results.iterrows():
        year = int(r["year"]) if pd.notna(r.get("year")) else "?"
        st.subheader(f"{r['title']} ({year})")
        st.caption(f"match {r['score']:.2f} · {r.get('genres', '')}")
        st.write(r["overview"])


# ==========================================================
# 7. MAIN APP
# ==========================================================
if not API_KEY:
    st.error("🔑 API Key missing! Check your .env file.")
else:
    uploaded_file = st.file_uploader("Upload Netflix Viewing History CSV (optional for search)", type="csv")

    history = []
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        df["Clean"] = df["Title"].str.split(":").str[0]  # clean titles
        history = list(set(df["Clean"].dropna().tolist()))  # unique watch history
        st.success(f"Loaded {len(history)} unique watched titles.")

    tab_match, tab_search = st.tabs(["🎯 Match score", "🔎 Describe what you want"])
    with tab_match:
        render_match_tab(history)
    with tab_search:
        render_search_tab(history)

st.caption("This product uses the TMDB API but is not endorsed or certified by TMDB.")
