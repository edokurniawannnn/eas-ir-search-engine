import os
import numpy as np
import pandas as pd
import ir_measures
from ir_measures import nDCG, MAP, MRR, P
from src.retriever import HybridSearchEngine
from src.indexer import set_seed

def run_evaluation(rated_csv_path: str, models_dir: str = "models", seed: int = 42):
    set_seed(seed)
    engine = HybridSearchEngine(models_dir=models_dir)

    df_rated = pd.read_csv(rated_csv_path, sep=None, engine="python", encoding="cp1252")
    df_rated["relevansi"] = pd.to_numeric(df_rated["relevansi"], errors="coerce").fillna(0).astype(int)

    qrels = {}
    for _, row in df_rated.iterrows():
        qrels.setdefault(row["query_id"], {})[row["id"]] = row["relevansi"]

    unique_queries = df_rated[["query_id", "query_text"]].drop_duplicates().values.tolist()
    metrics = [nDCG@10, MAP, MRR, P@5]
    methods = {"BM25 (Leksikal)": engine.search_bm25, "Dense Retrieval (E5)": engine.search_dense}

    results = []
    for name, fn in methods.items():
        run, latencies = {}, []
        for qid, qtext in unique_queries:
            res, lat = fn(qtext, top_k=10)
            latencies.append(lat)
            run[qid] = {doc["id"]: score for doc, score in res}
        scores = ir_measures.calc_aggregate(metrics, qrels, run)
        results.append({
            "Metode": name,
            "nDCG@10": round(scores[nDCG@10], 4),
            "MAP": round(scores[MAP], 4),
            "MRR": round(scores[MRR], 4),
            "P@5": round(scores[P@5], 4),
            "Latensi (ms)": round(np.mean(latencies), 2),
        })
    return pd.DataFrame(results)
