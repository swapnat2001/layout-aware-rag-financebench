import json
import os
import re
import time
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

CACHE_DIR = os.path.join("data", "parsed_cache")
QA_PATH = os.path.join("data", "financebench_qa.json")

# Using the cached p55-65 subset first; swap to "_full" once you cache all pages
NAIVE_CACHE = os.path.join(CACHE_DIR, "3M_2018_10K_p55-65_naive.json")
DOCLING_CACHE = os.path.join(CACHE_DIR, "3M_2018_10K_p55-65_docling.json")

EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RRF_K = 60


def tokenize(text):
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def reciprocal_rank_fusion(ranked_lists, k=60):
    scores = {}
    for ranked_ids in ranked_lists:
        for rank_idx, doc_id in enumerate(ranked_ids, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank_idx)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def compute_page_metrics(retrieved_chunks, gold_pages):
    """Returns (Hit@1, Hit@3, Hit@5, RR) based on unique retrieved pages in rank order."""
    seen = []
    for c in retrieved_chunks:
        p = c.get("page_no")
        if p is not None and p not in seen:
            seen.append(p)

    first_rank = None
    for idx, p in enumerate(seen, start=1):
        if p in gold_pages:
            first_rank = idx
            break

    hit1 = 1.0 if (first_rank is not None and first_rank <= 1) else 0.0
    hit3 = 1.0 if (first_rank is not None and first_rank <= 3) else 0.0
    hit5 = 1.0 if (first_rank is not None and first_rank <= 5) else 0.0
    rr = (1.0 / first_rank) if first_rank is not None else 0.0
    return hit1, hit3, hit5, rr, seen[:5]


def run_ablation(chunks, label, queries, embedder, reranker):
    print(f"\n=== Retrieval Ablation: {label} ({len(chunks)} chunks) ===")
    id_to_chunk = {c["chunk_id"]: c for c in chunks}
    ids = [c["chunk_id"] for c in chunks]
    texts = [c["text"] for c in chunks]

    # 1. Build ephemeral in-memory ChromaDB dense index
    client = chromadb.Client()
    col_name = f"col_{label.lower().replace(' ', '_')}"
    try:
        client.delete_collection(col_name)
    except Exception:
        pass
    col = client.create_collection(name=col_name)

    embs = embedder.encode(texts, normalize_embeddings=True).tolist()
    col.add(ids=ids, documents=texts, embeddings=embs)

    # 2. Build BM25 sparse index
    bm25 = BM25Okapi([tokenize(t) for t in texts])

    methods = ["Dense", "BM25", "Hybrid_RRF", "RRF+CrossEncoder"]
    totals = {m: {"h1": 0.0, "h3": 0.0, "h5": 0.0, "rr": 0.0} for m in methods}

    for q in queries:
        q_text = q["question"]
        gold_pages = [e["evidence_page_num"] + 1 for e in q.get("evidence", [])]
        print(f"\nQuery [{q['financebench_id']}] (Gold Page(s): {gold_pages}): {q_text[:80]}...")

        # Dense retrieval
        q_emb = embedder.encode([q_text], normalize_embeddings=True).tolist()
        dense_res = col.query(query_embeddings=q_emb, n_results=min(15, len(chunks)))
        dense_ids = dense_res["ids"][0]

        # BM25 retrieval
        bm25_scores = bm25.get_scores(tokenize(q_text))
        bm25_ranked = sorted(range(len(ids)), key=lambda i: bm25_scores[i], reverse=True)[:15]
        bm25_ids = [ids[i] for i in bm25_ranked]

        # Hybrid RRF (k=60)
        rrf_pairs = reciprocal_rank_fusion([dense_ids, bm25_ids], k=RRF_K)[:15]
        rrf_ids = [doc_id for doc_id, _ in rrf_pairs]

        # Cross-Encoder re-ranking over top-15 RRF candidates
        t0 = time.time()
        ce_pairs = [(q_text, id_to_chunk[cid]["text"]) for cid in rrf_ids]
        ce_scores = reranker.predict(ce_pairs)
        ce_ranked = sorted(zip(rrf_ids, ce_scores), key=lambda x: x[1], reverse=True)
        ce_ids = [cid for cid, _ in ce_ranked]
        ce_ms = (time.time() - t0) * 1000

        rankings = {
            "Dense": [id_to_chunk[i] for i in dense_ids],
            "BM25": [id_to_chunk[i] for i in bm25_ids],
            "Hybrid_RRF": [id_to_chunk[i] for i in rrf_ids],
            "RRF+CrossEncoder": [id_to_chunk[i] for i in ce_ids],
        }

        for m in methods:
            h1, h3, h5, rr, top_pages = compute_page_metrics(rankings[m], gold_pages)
            totals[m]["h1"] += h1
            totals[m]["h3"] += h3
            totals[m]["h5"] += h5
            totals[m]["rr"] += rr
            extra = f" | CE: {ce_ms:.0f}ms" if m == "RRF+CrossEncoder" else ""
            print(f"  {m:<18} -> Top Pages: {top_pages} | RR: {rr:.2f}{extra}")

    n = len(queries)
    print(f"\n--- Summary ({label}, n={n} queries) ---")
    print(f"{'Method':<18} | {'R@1':>6} | {'R@3':>6} | {'R@5':>6} | {'MRR':>6}")
    print("-" * 52)
    for m in methods:
        print(
            f"{m:<18} | {totals[m]['h1']/n:>6.2f} | {totals[m]['h3']/n:>6.2f} "
            f"| {totals[m]['h5']/n:>6.2f} | {totals[m]['rr']/n:>6.2f}"
        )


def main():
    with open(QA_PATH, "r", encoding="utf-8") as f:
        qa_data = json.load(f)

    # Filter to queries whose PDF is 3M_2018_10K.pdf and gold page is inside 55..65
    queries = [
        q for q in qa_data
        if q["pdf_file"] == "3M_2018_10K.pdf"
        and any(55 <= (e["evidence_page_num"] + 1) <= 65 for e in q.get("evidence", []))
    ]

    with open(NAIVE_CACHE, "r", encoding="utf-8") as f:
        naive_chunks = json.load(f)
    with open(DOCLING_CACHE, "r", encoding="utf-8") as f:
        docling_chunks = json.load(f)

    print(f"Loading embedding model ({EMBED_MODEL_NAME}) & cross-encoder ({RERANK_MODEL_NAME})...")
    embedder = SentenceTransformer(EMBED_MODEL_NAME)
    reranker = CrossEncoder(RERANK_MODEL_NAME)

    run_ablation(naive_chunks, "Naive PyMuPDF", queries, embedder, reranker)
    run_ablation(docling_chunks, "Docling Layout", queries, embedder, reranker)


if __name__ == "__main__":
    main()