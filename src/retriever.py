# Hybrid Retrieval (ChromaDB + BM25 + Weighted RRF
import os
import re
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.parser import load_cached_chunks

DEFAULT_CACHE_DIR = os.path.join("data", "parsed_cache")
DEFAULT_CHROMA_DIR = os.path.join("data", "chroma_db")
DEFAULT_COLLECTION = "financebench_docling"
DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"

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
    """Append canonical accounting phrases for common SEC acronyms."""
    expanded = text
    for pattern, replacement in SYNONYMS.items():
        if re.search(pattern, expanded, flags=re.IGNORECASE):
            expanded = expanded + " " + replacement
    return expanded


def tokenize_clean(text):
    """Lowercase alphanumeric tokenization with conversational stopwords removed."""
    tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    cleaned = []
    for token in tokens:
        if token not in STOPWORDS and len(token) > 1:
            cleaned.append(token)
    return cleaned


def weighted_rrf(ranked_lists, weights, k=60):
    """Combine multiple ranked ID lists using Weighted Reciprocal Rank Fusion."""
    scores = {}
    for ranked_ids, weight in zip(ranked_lists, weights):
        for rank_idx, doc_id in enumerate(ranked_ids, start=1):
            current = scores.get(doc_id, 0.0)
            scores[doc_id] = current + (weight / (k + rank_idx))

    sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_items


def deduplicate_by_page(candidates):
    """Keep only the highest-ranked chunk per page_no so fallback covers distinct pages."""
    seen_pages = set()
    unique_candidates = []
    for chunk in candidates:
        page_no = chunk.get("page_no")
        if page_no in seen_pages:
            continue
        seen_pages.add(page_no)
        unique_candidates.append(chunk)
    return unique_candidates


class HybridRetriever:
    """Persistent ChromaDB + per-document BM25 retriever fused via Weighted RRF."""

    def __init__(
        self,
        doc_names,
        cache_dir=DEFAULT_CACHE_DIR,
        chroma_dir=DEFAULT_CHROMA_DIR,
        collection_name=DEFAULT_COLLECTION,
        embed_model_name=DEFAULT_EMBED_MODEL,
    ):
        self.client = chromadb.PersistentClient(path=chroma_dir)
        self.collection = self.client.get_collection(name=collection_name)
        self.embedder = SentenceTransformer(embed_model_name)

        self.doc_chunks = {}
        self.doc_id_map = {}
        self.doc_table_ids = {}
        self.doc_table_bm25 = {}
        self.doc_all_ids = {}
        self.doc_all_bm25 = {}

        for doc_name in doc_names:
            chunks = load_cached_chunks(doc_name, cache_dir=cache_dir)
            self.doc_chunks[doc_name] = chunks

            id_map = {}
            all_ids = []
            all_corpus = []
            table_ids = []
            table_corpus = []

            for chunk in chunks:
                cid = chunk["chunk_id"]
                id_map[cid] = chunk
                all_ids.append(cid)
                all_corpus.append(tokenize_clean(chunk["text"]))

                if chunk["chunk_type"] == "table":
                    table_ids.append(cid)
                    table_corpus.append(tokenize_clean(chunk["text"]))

            self.doc_id_map[doc_name] = id_map
            self.doc_all_ids[doc_name] = all_ids
            self.doc_all_bm25[doc_name] = BM25Okapi(all_corpus)
            self.doc_table_ids[doc_name] = table_ids
            self.doc_table_bm25[doc_name] = BM25Okapi(table_corpus)

    def retrieve(
        self,
        doc_name,
        query,
        top_n=20,
        chunk_type="table",
        dense_weight=0.75,
        bm25_weight=0.25,
        rrf_k=60,
        dedupe_pages=False,
    ):
        """Retrieve ranked chunks for a filing using Dense + BM25 + Weighted RRF."""
        expanded_query = expand_financial_query(query)
        q_emb = self.embedder.encode([expanded_query], normalize_embeddings=True).tolist()

        if chunk_type is not None:
            where_filter = {
                "$and": [
                    {"doc_name": doc_name},
                    {"chunk_type": chunk_type},
                ]
            }
            bm25_index = self.doc_table_bm25[doc_name]
            candidate_ids = self.doc_table_ids[doc_name]
        else:
            where_filter = {"doc_name": doc_name}
            bm25_index = self.doc_all_bm25[doc_name]
            candidate_ids = self.doc_all_ids[doc_name]

        n_results = min(top_n, len(candidate_ids))
        dense_res = self.collection.query(
            query_embeddings=q_emb,
            n_results=n_results,
            where=where_filter,
        )
        dense_ids = dense_res["ids"][0]

        bm25_scores = bm25_index.get_scores(tokenize_clean(expanded_query))
        bm25_indices = sorted(
            range(len(candidate_ids)),
            key=lambda idx: bm25_scores[idx],
            reverse=True,
        )[:n_results]

        bm25_ids = []
        for idx in bm25_indices:
            bm25_ids.append(candidate_ids[idx])

        fused = weighted_rrf(
            [dense_ids, bm25_ids],
            [dense_weight, bm25_weight],
            k=rrf_k,
        )

        id_map = self.doc_id_map[doc_name]
        ranked_chunks = []
        for cid, _score in fused:
            ranked_chunks.append(id_map[cid])

        if dedupe_pages:
            ranked_chunks = deduplicate_by_page(ranked_chunks)

        return ranked_chunks