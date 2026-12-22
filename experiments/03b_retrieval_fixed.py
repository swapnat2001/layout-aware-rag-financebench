import json
import os
import re
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

CACHE_DIR = os.path.join("data", "parsed_cache")
QA_PATH = os.path.join("data", "financebench_qa.json")
DOCLING_CACHE = os.path.join(CACHE_DIR, "3M_2018_10K_p55-65_docling.json")

EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
RRF_K = 60

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as", "into",
    "what", "which", "who", "whom", "this", "that", "these", "those",
    "and", "or", "but", "if", "so", "it", "its", "their", "you", "your",
    "give", "response", "question", "answer", "assume", "following",
    "relying", "details", "shown", "based", "using", "only", "public",
    "equities", "analyst", "primarily", "please", "can", "could", "would",
}


def tokenize_clean(text):
    tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def weighted_rrf(ranked_lists, weights, k=60):
    scores = {}
    for ranked_ids, w in zip(ranked_lists, weights):
        for rank_idx, doc_id in enumerate(ranked_ids, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + w / (k + rank_idx)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def compute_page_metrics(retrieved_chunks, gold_pages):
    seen = []
    for c in retrieved_chunks:
        p = c.get("page_no")
        if p is not None and p not in seen:
            seen.append(p)
    first_rank = next((i for i, p in enumerate(seen, 1) if p in gold_pages), None)
    return (
        1.0 if (first_rank and first_rank <= 1) else 0.0,
        1.0 if (first_rank and first_rank <= 3) else 0.0,
        1.0 if (first_rank and first_rank <= 5) else 0.0,
        (1.0 / first_rank) if first_rank else 0.0,
        seen[:5],
    )


def main():
    with open(QA_PATH, "r", encoding="utf-8") as f:
        qa_data = json.load(f)
    queries = [
        q for q in qa_data
        if q["pdf_file"] == "3M_2018_10K.pdf"
        and any(55 <= (e["evidence_page_num"] + 1) <= 65 for e in q.get("evidence", []))
    ]
    with open(DOCLING_CACHE, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    id_to_chunk = {c["chunk_id"]: c for c in chunks}
    ids = [c["chunk_id"] for c in chunks]
    texts = [c["text"] for c in chunks]

    embedder = SentenceTransformer(EMBED_MODEL_NAME)
    embs = embedder.encode(texts, normalize_embeddings=True).tolist()

    client = chromadb.Client()
    col = client.create_collection(name="docling_v2")
    col.add(ids=ids, documents=texts, embeddings=embs)

    bm25 = BM25Okapi([tokenize_clean(t) for t in texts])

    configs = {
        "Dense_Only": (1.0, 0.0),
        "BM25_Clean": (0.0, 1.0),
        "RRF_50_50": (0.5, 0.5),
        "RRF_75_25": (0.75, 0.25),
    }
    totals = {k: {"h1": 0.0, "h3": 0.0, "h5": 0.0, "rr": 0.0} for k in configs}

    for q in queries:
        q_text = q["question"]
        gold_pages = [e["evidence_page_num"] + 1 for e in q.get("evidence", [])]
        print(f"\nQuery [{q['financebench_id']}] (Gold: {gold_pages}) | Clean tokens: {tokenize_clean(q_text)}")

        q_emb = embedder.encode([q_text], normalize_embeddings=True).tolist()
        dense_ids = col.query(query_embeddings=q_emb, n_results=min(15, len(chunks)))["ids"][0]

        bm25_scores = bm25.get_scores(tokenize_clean(q_text))
        bm25_ranked = sorted(range(len(ids)), key=lambda i: bm25_scores[i], reverse=True)[:15]
        bm25_ids = [ids[i] for i in bm25_ranked]

        for name, (wd, wb) in configs.items():
            if wd == 1.0:
                ranked = dense_ids
            elif wb == 1.0:
                ranked = bm25_ids
            else:
                ranked = [d for d, _ in weighted_rrf([dense_ids, bm25_ids], [wd, wb], k=RRF_K)]
            h1, h3, h5, rr, top_p = compute_page_metrics([id_to_chunk[i] for i in ranked], gold_pages)
            totals[name]["h1"] += h1
            totals[name]["h3"] += h3
            totals[name]["h5"] += h5
            totals[name]["rr"] += rr
            print(f"  {name:<12} -> Top Pages: {top_p} | RR: {rr:.2f}")

    n = len(queries)
    print(f"\n--- Summary v2 (Docling Layout, n={n} queries) ---")
    print(f"{'Method':<12} | {'R@1':>6} | {'R@3':>6} | {'R@5':>6} | {'MRR':>6}")
    print("-" * 46)
    for name in configs:
        print(
            f"{name:<12} | {totals[name]['h1']/n:>6.2f} | {totals[name]['h3']/n:>6.2f} "
            f"| {totals[name]['h5']/n:>6.2f} | {totals[name]['rr']/n:>6.2f}"
        )


if __name__ == "__main__":
    main()