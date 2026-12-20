import os
import re
import time
import pickle
import numpy as np
import faiss
import streamlit as st
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from sentence_transformers import SentenceTransformer

st.set_page_config(
    page_title="Pencarian Gizi & Kesehatan Kemenkes",
    layout="wide"
    
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    .header-card {
        background: linear-gradient(135deg, #0F766E 0%, #0E7490 60%, #0284C7 100%);
        padding: 2rem 2.4rem;
        border-radius: 16px;
        color: #FFFFFF;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 25px -5px rgba(15, 118, 110, 0.25);
    }
    .header-card h1 {
        font-size: 2rem;
        font-weight: 700;
        margin: 0 0 0.4rem 0;
        color: #FFFFFF;
    }
    .header-card p {
        font-size: 0.96rem;
        margin: 0;
        opacity: 0.92;
        color: #FFFFFF;
    }

    .disclaimer-card {
        background-color: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 4px solid #D97706;
        color: #92400E;
        padding: 0.9rem 1.2rem;
        border-radius: 10px;
        font-size: 0.88rem;
        line-height: 1.5;
        margin-bottom: 1.4rem;
    }

    /* Styling Khusus Kotak Pencarian (Search Box) */
    .search-label {
        font-size: 0.95rem;
        font-weight: 600;
        margin-bottom: 0.45rem;
        display: block;
    }
    div[data-testid="stTextInput"] > div > div {
        background-color: #FFFFFF !important;
        border: 2px solid #CBD5E1 !important;
        border-radius: 14px !important;
        padding: 4px 12px !important;
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.08);
        transition: all 0.2s ease;
    }
    div[data-testid="stTextInput"] > div > div:focus-within {
        border-color: #0F766E !important;
        box-shadow: 0 0 0 4px rgba(15, 118, 110, 0.2) !important;
    }
    /* Warna teks saat diketik */
    div[data-testid="stTextInput"] input {
        font-size: 1rem !important;
        padding: 10px 6px !important;
        color: #0F172A !important;
        -webkit-text-fill-color: #0F172A !important;
        caret-color: #0F766E !important;
    }
    /* Warna teks placeholder (contoh kueri) agar terlihat jelas */
    div[data-testid="stTextInput"] input::placeholder {
        color: #64748B !important;
        -webkit-text-fill-color: #64748B !important;
        opacity: 1 !important;
    }
    /* Sembunyikan tulisan "Press Enter to apply" */
    div[data-testid="InputInstructions"] {
        display: none !important;
    }

    /* Styling Tombol Cari */
    div[data-testid="stButton"] > button[kind="primary"] {
        background: linear-gradient(135deg, #0F766E 0%, #0E7490 100%);
        color: #FFFFFF;
        border: none;
        border-radius: 14px;
        padding: 0.78rem 1.2rem;
        font-weight: 600;
        font-size: 0.98rem;
        box-shadow: 0 6px 16px rgba(15, 118, 110, 0.22);
        transition: all 0.2s ease;
        height: 52px;
    }
    div[data-testid="stButton"] > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #115E59 0%, #155E75 100%);
        transform: translateY(-1px);
        box-shadow: 0 8px 20px rgba(15, 118, 110, 0.3);
    }

    .latency-pill {
        display: inline-block;
        background-color: #F1F5F9;
        color: #334155;
        padding: 4px 12px;
        border-radius: 8px;
        font-size: 0.82rem;
        margin-top: 0.6rem;
        margin-bottom: 0.9rem;
        border: 1px solid #E2E8F0;
    }

    .result-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #0F766E;
        border-radius: 12px;
        padding: 1.25rem 1.45rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .result-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(15, 23, 42, 0.08);
        border-color: #0E7490;
    }
    .result-title {
        font-size: 1.12rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 0.4rem 0;
        line-height: 1.35;
    }
    .result-meta {
        font-size: 0.8rem;
        color: #64748B;
        margin-bottom: 0.7rem;
    }
    .result-meta code {
        background-color: #F1F5F9;
        color: #0F766E;
        padding: 2px 6px;
        border-radius: 4px;
    }
    .result-snippet {
        font-size: 0.92rem;
        color: #334155;
        line-height: 1.6;
        margin-bottom: 0.75rem;
    }
    .result-link {
        font-size: 0.85rem;
        font-weight: 600;
        color: #0284C7 !important;
        text-decoration: none;
    }
    .result-link:hover {
        text-decoration: underline;
    }
</style>
""", unsafe_allow_html=True)

MODELS_DIR = "models"

@st.cache_resource
def load_resources():
    with open(os.path.join(MODELS_DIR, "documents.pkl"), "rb") as f:
        documents = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "bm25_index.pkl"), "rb") as f:
        bm25 = pickle.load(f)
    faiss_index = faiss.read_index(os.path.join(MODELS_DIR, "faiss.index"))
    encoder = SentenceTransformer("intfloat/multilingual-e5-base")

    stemmer = StemmerFactory().create_stemmer()
    stopwords = set(StopWordRemoverFactory().get_stop_words()) - {
        "tidak", "bukan", "jangan", "tanpa", "belum", "kurang", "lebih"
    }
    return documents, bm25, faiss_index, encoder, stemmer, stopwords

documents, bm25, faiss_index, encoder, stemmer, stopwords = load_resources()

def clean_for_dense(text: str) -> str:
    text = re.sub(r"<[^>]+>|http\S+|www\.\S+", " ", str(text))
    return re.sub(r"\s+", " ", text).strip()

def preprocess_for_bm25(text: str):
    text = re.sub(r"[^a-z0-9\s]", " ", clean_for_dense(text).lower())
    return [stemmer.stem(t) for t in text.split() if t not in stopwords and len(t) > 1]

def search_bm25(query: str, top_k: int = 5):
    t0 = time.perf_counter()
    scores = bm25.get_scores(preprocess_for_bm25(query))
    top_idx = np.argsort(scores)[::-1][:top_k]
    lat = (time.perf_counter() - t0) * 1000
    return [(documents[i], float(scores[i])) for i in top_idx], lat

def search_dense(query: str, top_k: int = 5):
    t0 = time.perf_counter()
    q_emb = encoder.encode([f"query: {clean_for_dense(query)}"], normalize_embeddings=True)
    scores, indices = faiss_index.search(np.array(q_emb, dtype=np.float32), top_k)
    lat = (time.perf_counter() - t0) * 1000
    return [(documents[idx], float(sc)) for idx, sc in zip(indices[0], scores[0])], lat

st.markdown("""
<div class="header-card">
    <h1>Sistem Pencarian Informasi Gizi & Kesehatan</h1>
    <p>Berbasis 1.200 Artikel Resmi Portal Ayo Sehat — Kementerian Kesehatan RI</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="disclaimer-card">
    <strong>Disclaimer Medis:</strong> Informasi pada sistem ini bersumber dari artikel edukasi resmi Kementerian Kesehatan RI 
    dan hanya ditujukan untuk keperluan informasi umum. Hasil pencarian <strong>bukan pengganti diagnosis, saran, 
    atau penanganan medis profesional</strong>. Konsultasikan kondisi kesehatan Anda dengan dokter atau tenaga kesehatan.
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Pengaturan Pencarian")
    mode = st.radio(
        "Metode Retrieval:",
        ["Bandingkan Keduanya (Side-by-Side)", "Dense Retrieval (Multilingual-E5)", "Baseline Leksikal (BM25)"]
    )
    top_k = st.slider("Jumlah Dokumen (Top-K):", min_value=3, max_value=10, value=5)
    st.markdown("---")
    st.markdown("**Contoh Kueri Uji:**")
    st.markdown("- `pencegahan stunting pada balita`\n- `cara mencegah anak tumbuh pendek`\n- `cara menurunkan tekanan darah tinggi tanpa obat`")

st.markdown('<span class="search-label">Masukkan pertanyaan atau kata kunci kesehatan:</span>', unsafe_allow_html=True)
col_input, col_btn = st.columns([6, 1], vertical_alignment="center")
with col_input:
    query = st.text_input(
        "Masukkan pertanyaan atau kata kunci kesehatan:",
        placeholder="Contoh: cara mencegah anak tumbuh pendek dan kurang gizi...",
        label_visibility="collapsed"
    )
with col_btn:
    st.button("Cari", type="primary", use_container_width=True)

def render_results(results, latency_ms):
    st.markdown(f'<div class="latency-pill">Waktu pencarian: <strong>{latency_ms:.2f} ms</strong></div>', unsafe_allow_html=True)
    for rank, (doc, score) in enumerate(results, start=1):
        snippet = doc["isi_artikel"][:320].strip() + "..."
        url_html = (
            f'<a class="result-link" href="{doc["url"]}" target="_blank">Baca Artikel Asli di Kemenkes ↗</a>'
            if "url" in doc and str(doc["url"]).startswith("http") else ""
        )
        st.markdown(f"""
        <div class="result-card">
            <div class="result-title">{rank}. {doc['judul']}</div>
            <div class="result-meta">ID: <code>{doc['id']}</code> | Skor Relevansi: <strong>{score:.4f}</strong></div>
            <div class="result-snippet">{snippet}</div>
            {url_html}
        </div>
        """, unsafe_allow_html=True)

if query.strip():
    if mode == "Dense Retrieval (Multilingual-E5)":
        res, lat = search_dense(query, top_k)
        render_results(res, lat)
    elif mode == "Baseline Leksikal (BM25)":
        res, lat = search_bm25(query, top_k)
        render_results(res, lat)
    else:
        col1, col2 = st.columns(2, gap="large")
        with col1:
            st.subheader("Baseline Leksikal (BM25)")
            res_b, lat_b = search_bm25(query, top_k)
            render_results(res_b, lat_b)
        with col2:
            st.subheader("Dense Retrieval (Multilingual-E5)")
            res_d, lat_d = search_dense(query, top_k)
            render_results(res_d, lat_d)