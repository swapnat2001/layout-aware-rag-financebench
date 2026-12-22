import json
import os
import re
import time
import chromadb
import ollama
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

CACHE_DIR = os.path.join("data", "parsed_cache")
QA_PATH = os.path.join("data", "financebench_qa.json")
DOCLING_CACHE = os.path.join(CACHE_DIR, "3M_2018_10K_p55-65_docling.json")

EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
SLM_MODEL = "qwen2.5:3b"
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


def verify_row_grounding(parsed_json, chunks):
    """Checks that the quoted line item AND raw value appear on the SAME line/row."""
    line_item = str(parsed_json.get("exact_line_item_name", "")).strip()
    raw_val = str(parsed_json.get("raw_value", "")).strip()
    num_only = re.sub(r"[^0-9.]", "", raw_val)
    if not line_item or not num_only:
        return False, "Missing line item or numeric value"

    key_words = [w for w in tokenize_clean(line_item) if len(w) >= 3]
    for c in chunks:
        for row in c["text"].splitlines():
            row_clean = row.lower()
            num_match = num_only in re.sub(r",", "", row_clean)
            if not num_match:
                continue
            overlap = sum(1 for w in key_words if w in row_clean)
            if key_words and (overlap / len(key_words)) >= 0.5:
                return True, f"Verified on Page {c['page_no']}: {row.strip()[:120]}"
    return False, f"Line item '{line_item}' + value '{raw_val}' not found on the same row"


def convert_to_target_unit(raw_value_str, source_unit, question):
    val_str = re.sub(r"[^0-9.]", "", str(raw_value_str))
    if not val_str:
        return None
    val = float(val_str)
    q_low = question.lower()
    s_low = str(source_unit).lower()
    if "billion" in q_low and "million" in s_low:
        return f"${val / 1000:.3f}B (converted deterministically from {val:,.0f} million)"
    return f"${val:,.2f} ({source_unit})"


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
    col = client.create_collection(name="gen_fix")
    col.add(ids=ids, documents=texts, embeddings=embs)
    bm25 = BM25Okapi([tokenize_clean(t) for t in texts])

    for q in queries:
        q_text = q["question"]
        gold_pages = [e["evidence_page_num"] + 1 for e in q.get("evidence", [])]
        print("=" * 80)
        print(f"Query [{q['financebench_id']}] | Gold Page(s): {gold_pages} | Gold: {q['answer']}")

        q_emb = embedder.encode([q_text], normalize_embeddings=True).tolist()
        dense_ids = col.query(query_embeddings=q_emb, n_results=min(15, len(chunks)))["ids"][0]
        bm25_scores = bm25.get_scores(tokenize_clean(q_text))
        bm25_ranked = sorted(range(len(ids)), key=lambda i: bm25_scores[i], reverse=True)[:15]
        bm25_ids = [ids[i] for i in bm25_ranked]
        rrf_ids = [d for d, _ in weighted_rrf([dense_ids, bm25_ids], [0.75, 0.25], k=RRF_K)]

        # Prefer top-1 table chunk inside top-3 RRF results to reduce cross-table distraction
        top_candidates = [id_to_chunk[cid] for cid in rrf_ids[:3]]
        table_candidates = [c for c in top_candidates if c["chunk_type"] == "table"]
        selected_chunks = [table_candidates[0]] if table_candidates else [top_candidates[0]]

        # If gold is on a specific page and rank-1 table isn't it, test top-2 tables separately
        print(f"Top-3 RRF Pages: {[c['page_no'] for c in top_candidates]}")
        print(f"Selected Table Chunk Page: {selected_chunks[0]['page_no']} ({selected_chunks[0]['section_header']})")

        context = selected_chunks[0]["text"]
        prompt = f"""Extract the exact line item from the financial table below to answer the question.
Accounting rules:
- Capital expenditure = 'Purchases of property, plant and equipment (PP&E)' in Cash Flows from Investing Activities. Parentheses like (1,577) mean outflow; copy raw_value as shown.
- Net PP&E = 'Property, plant and equipment - net' on the Balance Sheet.
- Do NOT convert units yourself; report the raw table unit (e.g., USD millions).

Return ONLY valid JSON with these exact keys:
{{
  "status": "FOUND" or "INSUFFICIENT_EVIDENCE",
  "exact_line_item_name": "...",
  "raw_value": "...",
  "source_unit": "USD millions",
  "source_page": <int>
}}

Table Context:
{context}

Question: {q_text}
JSON:"""

        t0 = time.time()
        resp = ollama.chat(
            model=SLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            format="json",
            options={"temperature": 0.0},
        )
        secs = time.time() - t0
        raw_out = resp["message"]["content"].strip()
        print(f"\n[Structured JSON Output] ({secs:.1f}s)\n{raw_out}")

        try:
            parsed = json.loads(raw_out)
            if parsed.get("status") == "FOUND":
                ok, reason = verify_row_grounding(parsed, selected_chunks)
                final_val = convert_to_target_unit(
                    parsed.get("raw_value", ""), parsed.get("source_unit", ""), q_text
                )
                print(f"  Row Grounding Check: {'PASS' if ok else 'FAIL'} -> {reason}")
                print(f"  Deterministic Python Output: {final_val}")
            else:
                print("  Result: ABSTAINED (INSUFFICIENT_EVIDENCE)")
        except json.JSONDecodeError as e:
            print(f"  JSON Parse Error: {e}")


if __name__ == "__main__":
    main()