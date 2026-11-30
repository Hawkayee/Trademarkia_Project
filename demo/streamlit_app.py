from pathlib import Path
from itertools import islice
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
        return encoder, gmm, index, documents, "Original project index"

    corpus = fetch_20newsgroups(subset="train", remove=("headers", "footers", "quotes"), random_state=42)
    documents = []
    for category in range(len(corpus.target_names)):
        candidates = (corpus.data[i].strip() for i in np.flatnonzero(corpus.target == category))
        documents.extend(islice((doc[:2400] for doc in candidates if len(doc) >= 120), 20))
    vectors = encoder.encode(documents, batch_size=16, show_progress_bar=False)
    gmm = GaussianMixture(n_components=22, covariance_type="diag", random_state=42).fit(vectors)
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)
    return encoder, gmm, index, documents, "20 Newsgroups sample · 20 posts per topic"


st.set_page_config(page_title="Semantic Search Cache", page_icon="🔎")
st.title("Semantic Search Cache")
st.write("Search newsgroup posts by meaning. Run a query twice to see your session’s cache in action.")
encoder, gmm, index, documents, source = load_search()
st.caption(f"{source} · {len(documents):,} documents · MiniLM embeddings")
if "cache" not in st.session_state:
    st.session_state.cache = SemanticCache(encoder, gmm, threshold=0.75)
cache = st.session_state.cache
with st.form("search"):
    query = st.text_input("Search the archive", "How do satellites stay in orbit?", max_chars=500)
    submitted = st.form_submit_button("Search", type="primary")
if submitted and query.strip():
    query = query.strip()
    hit, previous, score, result, cluster = cache.check_cache(query)
    if hit:
        st.success(f"Cache hit · cosine similarity {score:.3f}")
        st.text(f"Matched query: {previous}")
    else:
        vector = encoder.encode([query])
        _, indices = index.search(vector, 1)
        result = documents[int(indices[0, 0])]
        cache.add_to_cache(query, vector[0], result, cluster)
        st.info("Cache miss · searched the FAISS index")
    st.caption(f"Cache cluster {cluster}")
    st.subheader("Retrieved post")
    st.text(result)
stats = cache.get_stats()
st.caption(f"Session cache · {stats['hit_count']} hits · {stats['miss_count']} misses")
