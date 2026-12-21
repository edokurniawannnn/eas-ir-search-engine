import os
import numpy as np
import pandas as pd
import ir_measures
from ir_measures import nDCG, MAP, MRR, P
from scipy.stats import wilcoxon
from src.retriever import HybridSearchEngine
from src.indexer import set_seed

set_seed(42)
engine = HybridSearchEngine(models_dir="models")

df_rated = pd.read_csv(
    os.path.join("evaluation", "pooling_kandidat_dinilai.csv"),
    sep=None, engine="python", encoding="cp1252"
)
df_rated["relevansi"] = pd.to_numeric(df_rated["relevansi"], errors="coerce").fillna(0).astype(int)

qrels = {}
for _, row in df_rated.iterrows():
    qrels.setdefault(row["query_id"], {})[row["id"]] = row["relevansi"]

unique_queries = sorted(df_rated[["query_id", "query_text"]].drop_duplicates().values.tolist())
run_bm25, run_dense = {}, {}
for qid, qtext in unique_queries:
    res_b, _ = engine.search_bm25(qtext, top_k=10)
    res_d, _ = engine.search_dense(qtext, top_k=10)
    run_bm25[qid] = {doc["id"]: score for doc, score in res_b}
    run_dense[qid] = {doc["id"]: score for doc, score in res_d}

metrics = [nDCG@10, MAP, MRR, P@5]
per_q_bm25 = {m: {} for m in metrics}
per_q_dense = {m: {} for m in metrics}

for r in ir_measures.iter_calc(metrics, qrels, run_bm25):
    per_q_bm25[r.measure][r.query_id] = r.value
for r in ir_measures.iter_calc(metrics, qrels, run_dense):
    per_q_dense[r.measure][r.query_id] = r.value

qids = [q[0] for q in unique_queries]
rows = []
for m in metrics:
    b_scores = np.array([per_q_bm25[m].get(q, 0.0) for q in qids])
    d_scores = np.array([per_q_dense[m].get(q, 0.0) for q in qids])
    diff = d_scores - b_scores

    wins = int(np.sum(diff > 1e-9))
    ties = int(np.sum(np.abs(diff) <= 1e-9))
    losses = int(np.sum(diff < -1e-9))

    stat, p_val = wilcoxon(d_scores, b_scores, zero_method="wilcox", alternative="two-sided")
    rows.append({
        "Metrik": str(m),
        "Mean BM25": round(float(np.mean(b_scores)), 4),
        "Mean Dense": round(float(np.mean(d_scores)), 4),
        "Median Delta": round(float(np.median(diff)), 4),
        "Menang/Seri/Kalah (Dense)": f"{wins}/{ties}/{losses}",
        "Statistik W": round(float(stat), 4),
        "p-value": round(float(p_val), 6),
        "Keputusan (alpha=0.05)": "Signifikan (Tolak H0)" if p_val < 0.05 else "Tidak Signifikan (Gagal Tolak H0)"
    })

df_wilcoxon = pd.DataFrame(rows)
print("\nHASIL UJI SIGNIFIKANSI WILCOXON SIGNED-RANK TEST (N = 20 KUERI, SEED = 42)")
print("=" * 105)
print(df_wilcoxon.to_string(index=False))
print("=" * 105)

# Simpan pula skor per-kueri untuk lampiran/audit
df_per_query = pd.DataFrame({"query_id": qids})
for m in metrics:
    df_per_query[f"BM25_{m}"] = [round(per_q_bm25[m].get(q, 0.0), 4) for q in qids]
    df_per_query[f"Dense_{m}"] = [round(per_q_dense[m].get(q, 0.0), 4) for q in qids]
df_per_query.to_csv("hasil_evaluasi_per_kueri.csv", index=False)
print("Skor per-kueri tersimpan di: hasil_evaluasi_per_kueri.csv")