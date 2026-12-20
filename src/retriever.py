import os
import time
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from src.preprocess import TextPreprocessor

class HybridSearchEngine:
    def __init__(self, models_dir: str = "models"):
        with open(os.path.join(models_dir, "documents.pkl"), "rb") as f:
            self.documents = pickle.load(f)
        with open(os.path.join(models_dir, "bm25_index.pkl"), "rb") as f:
            self.bm25 = pickle.load(f)
        self.faiss_index = faiss.read_index(os.path.join(models_dir, "faiss.index"))
        self.encoder = SentenceTransformer("intfloat/multilingual-e5-base")
        self.prep = TextPreprocessor()

    def search_bm25(self, query: str, top_k: int = 10):
        t0 = time.perf_counter()
        scores = self.bm25.get_scores(self.prep.preprocess_for_bm25(query))
        top_idx = np.argsort(scores)[::-1][:top_k]
        lat = (time.perf_counter() - t0) * 1000
        return [(self.documents[i], float(scores[i])) for i in top_idx], lat

    def search_dense(self, query: str, top_k: int = 10):
        t0 = time.perf_counter()
        q_emb = self.encoder.encode(
            [f"query: {self.prep.clean_for_dense(query)}"], normalize_embeddings=True
        )
        scores, indices = self.faiss_index.search(np.array(q_emb, dtype=np.float32), top_k)
        lat = (time.perf_counter() - t0) * 1000
        return [(self.documents[idx], float(sc)) for idx, sc in zip(indices[0], scores[0])], lat
