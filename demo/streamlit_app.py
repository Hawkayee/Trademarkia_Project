from pathlib import Path
from itertools import islice
from time import perf_counter
from html import escape
import re
from textwrap import shorten
import pickle
import sys

import faiss
import joblib
import numpy as np
import streamlit as st
import torch
from sentence_transformers import SentenceTransformer
from sklearn.datasets import fetch_20newsgroups
from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cache import SemanticCache


@st.cache_resource(show_spinner="Loading the embedding model and search index…")
def load_search():
    torch.set_num_threads(2)
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    data = ROOT / "data"
    files = [data / name for name in ("gmm_model.pkl", "corpus_index.faiss", "corpus_metadata.pkl")]
    if all(path.is_file() for path in files):
        gmm = joblib.load(files[0])
        index = faiss.read_index(str(files[1]))
        with files[2].open("rb") as stream:
            documents = pickle.load(stream)["documents"]
        return encoder, gmm, index, documents, ["Archive"] * len(documents), "Original project index"

    corpus = fetch_20newsgroups(subset="train", remove=("headers", "footers", "quotes"), random_state=42)
    documents = []
    topics = []
    for category in range(len(corpus.target_names)):
        candidates = (corpus.data[i].strip() for i in np.flatnonzero(corpus.target == category))
        sample = list(islice((doc[:2400] for doc in candidates if len(doc) >= 120), 20))
        documents.extend(sample)
        topics.extend([corpus.target_names[category]] * len(sample))
    vectors = encoder.encode(documents, batch_size=16, show_progress_bar=False)
    gmm = GaussianMixture(n_components=22, covariance_type="diag", random_state=42).fit(vectors)
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)
    return encoder, gmm, index, documents, topics, "20 Newsgroups sample"


st.set_page_config(page_title="Semantic Search Studio", page_icon=":material/travel_explore:", layout="wide")
st.html("""
<style>
.stMainBlockContainer {max-width:1170px;padding-top:2.6rem}
.st-key-masthead {background:radial-gradient(ellipse at 95% 100%,#175e61,transparent 56%),#102f43;
 color:#fff;border-radius:20px;padding:clamp(1.4rem,4vw,3.3rem);margin-bottom:.6rem}
.st-key-masthead h1 {color:white;letter-spacing:-.055em;font-size:clamp(2.2rem,5vw,4rem);line-height:1.04}
.st-key-masthead p {color:#d2e7e6;max-width:55ch}
.st-key-masthead .collection {color:#95e9ca;font-size:.78rem;text-transform:uppercase;letter-spacing:.13em;font-weight:700}
[data-testid="stMetricValue"] {font-variant-numeric:tabular-nums;letter-spacing:-.04em}
[data-testid="stMetric"] {border-top:3px solid #19816f}
.stTabs [role="tab"] {font-weight:650}
[class*="st-key-resultcard_"] {flex:1 1 260px!important;min-width:min(250px,100%)!important;
 border-top:4px solid #36aa90!important;background:linear-gradient(145deg,rgba(57,164,143,.09),transparent 65%);transition:box-shadow .18s}
[class*="st-key-resultcard_"]:focus-within,[class*="st-key-resultcard_"]:hover {box-shadow:0 6px 22px rgba(20,115,110,.18)}
.result-meta {display:flex;justify-content:space-between;align-items:center;gap:8px;font-size:.77rem;font-weight:650}
.result-topic {background:#164e50;color:#d5fff0;border-radius:20px;padding:4px 10px}
.result-title {font:650 1.28rem/1.24 system-ui;margin:1rem 0 .65rem}
.result-preview {line-height:1.55;font-size:.96rem}
.result-preview mark {background:#f5dc95;color:#302610;border-radius:3px;padding:0 2px}
</style>
""")
with st.container(key="masthead"):
    st.html('<span class="collection">20 Newsgroups Archive</span>')
    st.title("Semantic Search Studio")
    st.write("Find related posts by meaning and inspect how the semantic cache handles each search.")

encoder, gmm, index, documents, topics, source = load_search()
state = st.session_state
if "studio_cache" not in state:
    state.studio_cache = SemanticCache(encoder, gmm, threshold=0.75)
    state.events = []
    state.current = None
cache = state.studio_cache


def run_search(text):
    query = text.strip()
    if not query:
        st.warning("Enter a question or choose an example.")
        return
    start = perf_counter()
    hit, previous, score, matches, cluster = cache.check_cache(query)
    if not hit:
        vector = encoder.encode([query])
        _, positions = index.search(vector, min(3, len(documents)))
        matches = [int(i) for i in positions[0] if i >= 0]
        cache.add_to_cache(query, vector[0], matches, cluster)
    event = dict(query=query, hit=hit, previous=previous, score=score, cluster=cluster,
                 matches=matches, ms=(perf_counter() - start) * 1000)
    state.current = event
    state.events = (state.events + [event])[-50:]


def example(text):
    state.question = text
    run_search(text)


def reset():
    cache.flush()
    state.events = []
    state.current = None
    state.question = ""


state.setdefault("saved_posts", [])


def toggle_saved(pos):
    if pos in state.saved_posts:
        state.saved_posts.remove(pos)
    else:
        state.saved_posts.append(pos)


def excerpt_parts(pos):
    text = re.sub(r"^Archive-name:.*?\$\s*", "", documents[pos].strip(), count=1, flags=re.S) if "Last-modified:" in documents[pos][:180] else documents[pos]
    text = re.sub(r"^Date:.*?\$\s*", "", text.strip())
    words = " ".join(text.split()) or "Archive post"
    lead = re.split(r"(?<=[.!?])\s|\sInformation on\b", words, maxsplit=1)[0]
    title = shorten(lead, width=86, placeholder="…")
    remainder = words[len(title.rstrip("…")):].lstrip(" .,;:–-")
    return title, shorten(remainder, width=215, placeholder="…")


def highlight(text, query):
    tokens = {word for word in re.findall(r"\w+", query) if len(word) > 3}
    if not tokens:
        return escape(text)
    pattern = r"\b(" + "|".join(re.escape(word) for word in tokens) + r")\b"
    parts = re.split(pattern, text, flags=re.I)
    return "".join(f"<mark>{escape(part)}</mark>" if i % 2 else escape(part) for i, part in enumerate(parts))


@st.dialog("Post reader", width="large")
def read_post(pos):
    st.caption(f"{topics[pos]} · Archive post {pos + 1}")
    st.text(documents[pos])


def post_card(pos, context, rank=None, query=""):
    title, snippet = excerpt_parts(pos)
    with st.container(key=f"resultcard_{context}_{pos}", border=True):
        label = f"Rank {rank:02d}" if rank else f"Post {pos + 1}"
        st.html(f'<div class="result-meta"><span>{label}</span><span class="result-topic">{escape(topics[pos])}</span></div>'
                f'<h3 class="result-title">{escape(title)}</h3><div class="result-preview">{highlight(snippet, query)}</div>')
        with st.container(horizontal=True):
            if st.button("Read post", key=f"read_{context}_{pos}", icon=":material/menu_book:"):
                read_post(pos)
            saved = pos in state.saved_posts
            st.button("Remove" if saved else "Save", key=f"save_{context}_{pos}",
                      icon=":material/bookmark:" if saved else ":material/bookmark_add:",
                      on_click=toggle_saved, args=(pos,))


search_tab, saved_tab, activity_tab, archive_tab = st.tabs(["Search workspace", "Reading list", "Session activity", "Browse archive"])
with search_tab:
    with st.container(border=True):
        st.subheader("Search the archive")
        with st.form("query_form", border=False):
            question = st.text_input("Your question", key="question", max_chars=500,
                                     placeholder="How do satellites stay in orbit?")
            submit = st.form_submit_button("Search posts", type="primary", icon=":material/search:")
        if submit:
            run_search(question)
        with st.container(horizontal=True):
            for label, prompt in [
                ("Satellite orbits", "How do satellites stay in orbit?"),
                ("Computer graphics", "How can I render a 3D image on a computer?"),
                ("Ice hockey", "How did the hockey teams perform in the playoffs?"),
            ]:
                st.button(label, on_click=example, args=(prompt,))
    event = state.current
    if event:
        st.subheader("Search results")
        st.text(event["query"])
        if event["hit"]:
            st.success(f"Cache hit · similarity {event['score']:.3f}")
            st.text(f"Matched query: {event['previous']}")
        else:
            st.info("Cache miss · retrieved from the FAISS index")
        st.caption(f"{len(event['matches'])} ranked posts · Cache cluster {event['cluster']} · {event['ms']:.0f} ms")
        with st.container(horizontal=True, gap="medium"):
            for rank, pos in enumerate(event["matches"], 1):
                post_card(pos, "search", rank, event["query"])
    else:
        st.caption(f"{len(documents):,} indexed posts · Up to 3 results per query · Ranked by MiniLM embedding distance")

with saved_tab:
    st.subheader("Reading list")
    if state.saved_posts:
        st.caption(f"{len(state.saved_posts)} saved in this session")
        with st.container(horizontal=True, gap="medium"):
            for pos in reversed(state.saved_posts):
                post_card(pos, "saved")
    else:
        st.info("Select Save on a search result to keep it here during this session.")

with activity_tab:
    st.subheader("Session activity")
    stats = cache.get_stats()
    for column, label, value in zip(st.columns(3), ("Searches", "Cache hits", "Hit rate"),
                                    (stats["miss_count"] + stats["hit_count"], stats["hit_count"], f"{stats['hit_rate']:.0%}")):
        column.metric(label, value, border=True)
    if state.events:
        st.caption("Your latest 50 searches, newest first. Time includes encoding and retrieval.")
        st.dataframe([{"Query": e["query"], "Source": "Cache" if e["hit"] else "FAISS",
                       "Cluster": e["cluster"], "Time (ms)": round(e["ms"], 1)}
                      for e in reversed(state.events)], hide_index=True, width="stretch")
        st.button("Clear session history and cache", icon=":material/delete_sweep:", on_click=reset)
    else:
        st.info("Run a search to see its source, cluster, and elapsed time here.")

with archive_tab:
    st.subheader("Browse the collection")
    st.caption(f"{source} · {len(documents):,} indexed posts")
    topic = st.selectbox("Newsgroup", sorted(set(topics)))
    subset = [i for i, name in enumerate(topics) if name == topic]
    selected = st.selectbox("Post", subset, format_func=lambda i: f"Post {i + 1} · {' '.join(documents[i].split())[:78]}")
    with st.container(border=True):
        st.markdown(f"**{topic} · Post {selected + 1}**")
        st.text(documents[selected])
