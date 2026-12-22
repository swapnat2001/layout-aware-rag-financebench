import csv
import json
import os
import re
import time
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

CACHE_DIR = os.path.join("data", "parsed_cache")
CHROMA_DIR = os.path.join("data", "chroma_db")
COLLECTION_NAME = "financebench_docling"
QA_PATH = os.path.join("data", "financebench_qa.json")
RESULTS_CSV = os.path.join("data", "results_08b_reranker.csv")

TARGET_DOCS = [
    "3M_2018_10K",
    "3M_2022_10K",
    "3M_2023Q2_10Q",
    "ACTIVISIONBLIZZARD_2019_10K",
    "ADOBE_2015_10K",
]

EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RRF_K = 60
RERANK_TOP_N = 15

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as", "into",
    "what", "which", "who", "whom", "this", "that", "these", "those",
    "and", "or", "but", "if", "so", "it", "its", "their", "you", "your",
    "give", "response", "question", "answer", "assume", "following",
    "relying", "details", "shown", "based", "using", "only", "public",
    "equities", "analyst", "primarily", "please", "can", "could", "would",
}

SYNONYMS = {
    r"\bppne\b": "property plant and equipment net pp&e",
    r"\bpp&e\b": "property plant and equipment net",
    r"\bcapex\b": "capital expenditure purchases of property plant and equipment",
    r"\bcapital expenditure\b": "capital expenditure purchases of property plant and equipment",
}


def expand_financial_query(text):
    expanded = text
    for pattern, repl in SYNONYMS.items():
        if re.search(pattern, expanded, flags=re.IGNORECASE):
            expanded = expanded + " " + repl
    return expanded


def tokenize_clean(text):
    tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    cleaned = []
    for t in tokens:
        if t not in STOPWORDS and len(t) > 1:
            cleaned.append(t)
    return cleaned


def weighted_rrf(ranked_lists, weights, k=60):
    scores = {}
    for ranked_ids, w in zip(ranked_lists, weights):
        for rank_idx, doc_id in enumerate(ranked_ids, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + w / (k + rank_idx)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def compute_first_hit_rank(ranked_pages, gold_pages):
    for idx, p in enumerate(ranked_pages, start=1):
        if p in gold_pages:
            return idx
    return None


def summarize_metrics(rows, rank_key):
    n = len(rows)
    r1 = 0
    r3 = 0
    r5 = 0
    mrr_sum = 0.0

    for r in rows:
        rank_val = r[rank_key]
        if rank_val != "":
            rv = int(rank_val)
            if rv <= 1:
                r1 += 1
            if rv <= 3:
                r3 += 1
            if rv <= 5:
                r5 += 1
            mrr_sum += 1.0 / rv

    return {
        "r1": r1,
        "r3": r3,
        "r5": r5,
        "mrr": mrr_sum / n if n > 0 else 0.0,
    }


def main():
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    col = client.get_collection(name=COLLECTION_NAME)
    print(f"Loaded Persistent ChromaDB '{COLLECTION_NAME}' with {col.count()} vectors.")

    # Pre-load per-document table pools & BM25 indexes
    doc_bm25 = {}
    doc_table_ids = {}
    doc_id_to_chunk = {}
    for doc_name in TARGET_DOCS:
        cache_path = os.path.join(CACHE_DIR, f"{doc_name}_full_docling.json")
        with open(cache_path, "r", encoding="utf-8") as f:
            chunks = json.load(f)
        tables = []
        for c in chunks:
            if c["chunk_type"] == "table":
                tables.append(c)
        doc_table_ids[doc_name] = [c["chunk_id"] for c in tables]
        doc_id_to_chunk[doc_name] = {c["chunk_id"]: c for c in tables}
        doc_bm25[doc_name] = BM25Okapi([tokenize_clean(c["text"]) for c in tables])
        print(f"  {doc_name}: {len(tables)} tables ready")

    print(f"\nLoading embedder: {EMBED_MODEL_NAME}")
    embedder = SentenceTransformer(EMBED_MODEL_NAME)

    print(f"Loading cross-encoder reranker: {RERANKER_MODEL_NAME}")
    reranker = CrossEncoder(RERANKER_MODEL_NAME)

    with open(QA_PATH, "r", encoding="utf-8") as f:
        qa_data = json.load(f)
    eval_qs = []
    for q in qa_data:
        if q["doc_name"] in TARGET_DOCS:
            eval_qs.append(q)

    print(f"\nComparing RRF (75/25) vs. RRF + Cross-Encoder on {len(eval_qs)} matched QAs...\n")
    results = []

    for i, q in enumerate(eval_qs, start=1):
        doc_name = q["doc_name"]
        q_text = q["question"]
        q_expanded = expand_financial_query(q_text)
        gold_pages = sorted({e["evidence_page_num"] + 1 for e in q.get("evidence", [])})

        # 1. Dense + BM25 + Weighted RRF (75/25)
        q_emb = embedder.encode([q_expanded], normalize_embeddings=True).tolist()
        dense_ids = col.query(
            query_embeddings=q_emb,
            n_results=min(20, len(doc_table_ids[doc_name])),
            where={"$and": [{"doc_name": doc_name}, {"chunk_type": "table"}]},
        )["ids"][0]

        ids = doc_table_ids[doc_name]
        bm25_scores = doc_bm25[doc_name].get_scores(tokenize_clean(q_expanded))
        bm25_ranked = sorted(range(len(ids)), key=lambda idx: bm25_scores[idx], reverse=True)[:20]
        bm25_ids = [ids[idx] for idx in bm25_ranked]

        rrf_pairs = weighted_rrf([dense_ids, bm25_ids], [0.75, 0.25], k=RRF_K)
        rrf_ids = [d for d, _ in rrf_pairs]
        id_map = doc_id_to_chunk[doc_name]

        rrf_candidates = [id_map[cid] for cid in rrf_ids]
        rrf_pages = [c["page_no"] for c in rrf_candidates]
        rrf_rank = compute_first_hit_rank(rrf_pages, gold_pages)

        # 2. Cross-Encoder Re-Ranking on Top-N RRF candidates
        top_n_candidates = rrf_candidates[:RERANK_TOP_N]
        pairs = []
        for c in top_n_candidates:
            # Truncate very wide tables slightly so CPU inference stays fast
            pairs.append((q_expanded, c["text"][:2000]))

        t0 = time.time()
        ce_scores = reranker.predict(pairs)
        rerank_sec = time.time() - t0

        scored_candidates = list(zip(top_n_candidates, ce_scores))
        scored_candidates.sort(key=lambda x: float(x[1]), reverse=True)
        reranked_pages = [c["page_no"] for c, _ in scored_candidates]
        rerank_rank = compute_first_hit_rank(reranked_pages, gold_pages)

        print(
            f"[{i:2d}/{len(eval_qs)}] {q['financebench_id']} | {doc_name} | Gold: {gold_pages}\n"
            f"   RRF Top-5:      {rrf_pages[:5]} (Rank: {rrf_rank})\n"
            f"   Reranked Top-5: {reranked_pages[:5]} (Rank: {rerank_rank}) | {rerank_sec:.2f}s"
        )

        results.append({
            "financebench_id": q["financebench_id"],
            "doc_name": doc_name,
            "gold_pages": str(gold_pages),
            "rrf_rank": rrf_rank if rrf_rank is not None else "",
            "rerank_rank": rerank_rank if rerank_rank is not None else "",
            "rrf_top5": str(rrf_pages[:5]),
            "rerank_top5": str(reranked_pages[:5]),
            "rerank_sec": round(rerank_sec, 3),
        })

    # Save CSV
    fieldnames = list(results[0].keys())
    with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    # Aggregate comparison
    n = len(results)
    rrf_m = summarize_metrics(results, "rrf_rank")
    ce_m = summarize_metrics(results, "rerank_rank")

    print("\n" + "=" * 75)
    print(f"ABLATION SUMMARY: RRF (75/25) vs. RRF + Cross-Encoder (n={n})")
    print(f"{'Metric':<18} | {'RRF (75/25)':<18} | {'RRF + Cross-Encoder':<20}")
    print("-" * 75)
    print(f"{'Recall@1':<18} | {rrf_m['r1']}/{n} ({100*rrf_m['r1']/n:4.1f}%)     | {ce_m['r1']}/{n} ({100*ce_m['r1']/n:4.1f}%)")
    print(f"{'Recall@3':<18} | {rrf_m['r3']}/{n} ({100*rrf_m['r3']/n:4.1f}%)     | {ce_m['r3']}/{n} ({100*ce_m['r3']/n:4.1f}%)")
    print(f"{'Recall@5':<18} | {rrf_m['r5']}/{n} ({100*rrf_m['r5']/n:4.1f}%)     | {ce_m['r5']}/{n} ({100*ce_m['r5']/n:4.1f}%)")
    print(f"{'MRR':<18} | {rrf_m['mrr']:.3f}              | {ce_m['mrr']:.3f}")
    print("=" * 75)
    print(f"Saved CSV -> {RESULTS_CSV}")


if __name__ == "__main__":
    main()