import os
import random
import pickle
import numpy as np
import pandas as pd
import torch
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from src.preprocess import TextPreprocessor

def set_seed(seed: int = 42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def build_indices(corpus_csv_path: str, models_dir: str, seed: int = 42):
    set_seed(seed)
    os.makedirs(models_dir, exist_ok=True)

    df = pd.read_csv(corpus_csv_path)
    documents = df.to_dict(orient="records")
    prep = TextPreprocessor()

    # Build BM25 Index (Judul bobot 2x)
    tokenized_corpus = [
        prep.preprocess_for_bm25(f"{doc['judul']} {doc['judul']} {doc['isi_artikel']}")
        for doc in documents
    ]
    bm25 = BM25Okapi(tokenized_corpus, k1=1.5, b=0.75)

    # Dense Retrieval Faiss Index
    encoder = SentenceTransformer("intfloat/multilingual-e5-base")
    passages = [
        f"passage: {prep.clean_for_dense(doc['judul'])}. {prep.clean_for_dense(doc['isi_artikel'])}"
        for doc in documents
    ]
    embeddings = encoder.encode(passages, normalize_embeddings=True, show_progress_bar=True)
    embeddings = np.array(embeddings, dtype=np.float32)

    faiss_index = faiss.IndexFlatIP(embeddings.shape[1])
    faiss_index.add(embeddings)

    # Simpan Indeks
    with open(os.path.join(models_dir, "documents.pkl"), "wb") as f:
        pickle.dump(documents, f)
    with open(os.path.join(models_dir, "bm25_index.pkl"), "wb") as f:
        pickle.dump(bm25, f)
    faiss.write_index(faiss_index, os.path.join(models_dir, "faiss.index"))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Bangun ulang indeks BM25 dan FAISS.")
    parser.add_argument(
        "--corpus",
        default="korpus_1200_artikel_kemenkes_clean.csv",
        help="Path file CSV korpus bersih.",
    )
    parser.add_argument(
        "--models-dir",
        default="models",
        help="Direktori output untuk menyimpan indeks.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed tetap untuk reproduktibilitas.",
    )
    args = parser.parse_args()
    build_indices(args.corpus, args.models_dir, seed=args.seed)
    print(f"Indeks BM25 & FAISS berhasil dibangun di '{args.models_dir}' (seed={args.seed}).")
