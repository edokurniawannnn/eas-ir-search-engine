import os
import re
import time
import random
import pickle
import numpy as np
import pandas as pd
import torch
import faiss
import ir_measures
from ir_measures import nDCG, MAP, MRR, P
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from sentence_transformers import SentenceTransformer

SEED = 42

def set_seed(seed: int = SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(SEED)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
EVAL_DIR = os.path.join(BASE_DIR, "evaluation")

# Muat Indeks di models/
with open(os.path.join(MODELS_DIR, "documents.pkl"), "rb") as f:
    documents = pickle.load(f)
with open(os.path.join(MODELS_DIR, "bm25_index.pkl"), "rb") as f:
    bm25 = pickle.load(f)
faiss_index = faiss.read_index(os.path.join(MODELS_DIR, "faiss.index"))
encoder = SentenceTransformer("intfloat/multilingual-e5-base")

# Praproses Pencarian
class TextPreprocessor:
    def __init__(self):
        self.stemmer = StemmerFactory().create_stemmer()
        stopwords = set(StopWordRemoverFactory().get_stop_words())
        self.stopwords = stopwords - {"tidak", "bukan", "jangan", "tanpa", "belum", "kurang", "lebih"}

    def clean_for_dense(self, text):
        text = re.sub(r"<[^>]+>|http\S+|www\.\S+", " ", str(text))
        return re.sub(r"\s+", " ", text).strip()

    def preprocess_for_bm25(self, text):
        text = re.sub(r"[^a-z0-9\s]", " ", self.clean_for_dense(text).lower())
        return [self.stemmer.stem(t) for t in text.split() if t not in self.stopwords and len(t) > 1]

prep = TextPreprocessor()

def search_bm25(query, top_k=10):
    t0 = time.perf_counter()
    scores = bm25.get_scores(prep.preprocess_for_bm25(query))
    top_idx = np.argsort(scores)[::-1][:top_k]
    lat = (time.perf_counter() - t0) * 1000
    return [(documents[i], float(scores[i])) for i in top_idx], lat

def search_dense(query, top_k=10):
    t0 = time.perf_counter()
    q_emb = encoder.encode([f"query: {prep.clean_for_dense(query)}"], normalize_embeddings=True)
    scores, indices = faiss_index.search(np.array(q_emb, dtype=np.float32), top_k)
    lat = (time.perf_counter() - t0) * 1000
    return [(documents[idx], float(sc)) for idx, sc in zip(indices[0], scores[0])], lat

if __name__ == "__main__":
    # Ambil Data Dinilai
    rated_path = os.path.join(EVAL_DIR, "pooling_kandidat_dinilai.csv")
    df_rated = pd.read_csv(rated_path, sep=None, engine="python", encoding="cp1252")
    df_rated["relevansi"] = pd.to_numeric(df_rated["relevansi"], errors="coerce").fillna(0).astype(int)

    qrels = {}
    for _, row in df_rated.iterrows():
        qid = row["query_id"]
        qrels.setdefault(qid, {})[row["id"]] = row["relevansi"]

    # Ambil Query Unik
    unique_queries = df_rated[["query_id", "query_text", "tipe_kueri"]].drop_duplicates().values.tolist()

    # Metrik Evaluasi
    metrics = [nDCG@10, MAP, MRR, P@5]
    methods = {"BM25 (Leksikal)": search_bm25, "Dense Retrieval (E5)": search_dense}

    summary_rows = []
    for name, fn in methods.items():
        run = {}
        latencies = []
        for qid, qtext, _ in unique_queries:
            res, lat = fn(qtext, top_k=10)
            latencies.append(lat)
            run[qid] = {doc["id"]: score for doc, score in res}

        scores = ir_measures.calc_aggregate(metrics, qrels, run)
        summary_rows.append({
            "Metode": name,
            "nDCG@10": round(scores[nDCG@10], 4),
            "MAP": round(scores[MAP], 4),
            "MRR": round(scores[MRR], 4),
            "P@5": round(scores[P@5], 4),
            "Rata-rata Latensi (ms)": round(np.mean(latencies), 2)
        })

    print("\nHASIL EVALUASI KESELURUHAN (20 KUERI)")
    print("=" * 75)
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print("=" * 75)

    # Ukuran Indeks di Memori
    bm25_size = os.path.getsize(os.path.join(MODELS_DIR, "bm25_index.pkl")) / (1024 * 1024)
    faiss_size = os.path.getsize(os.path.join(MODELS_DIR, "faiss.index")) / (1024 * 1024)
    print(f"Ukuran Indeks BM25  : {bm25_size:.2f} MB")
    print(f"Ukuran Indeks FAISS : {faiss_size:.2f} MB")