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
MAX_TABLE_ATTEMPTS = 3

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


def verify_row_grounding(parsed_json, chunk):
    line_item = str(parsed_json.get("exact_line_item_name", "")).strip()
    raw_val = str(parsed_json.get("raw_value", "")).strip()
    num_only = re.sub(r"[^0-9.]", "", raw_val)
    if not line_item or not num_only:
        return False, "Missing line item or numeric value"

    key_words = [w for w in tokenize_clean(line_item) if len(w) >= 3]
    for row in chunk["text"].splitlines():
        row_clean = row.lower()
        if num_only not in re.sub(r",", "", row_clean):
            continue
        overlap = sum(1 for w in key_words if w in row_clean)
        if key_words and (overlap / len(key_words)) >= 0.5:
            return True, f"Verified on Page {chunk['page_no']}: {row.strip()[:100]}"
    return False, f"'{line_item}' + '{raw_val}' not found on same row of Page {chunk['page_no']}"


def convert_to_target_unit(raw_value_str, source_unit, question):
    val_str = re.sub(r"[^0-9.]", "", str(raw_value_str))
    if not val_str:
        return None
    val = float(val_str)
    if "billion" in question.lower() and "million" in str(source_unit).lower():
        return f"${val / 1000:.3f}B (from {val:,.0f} million)"
    return f"${val:,.2f} ({source_unit})"


def query_single_table(chunk, question):
    prompt = f"""Extract the exact line item from the financial table below to answer the question.
Rules:
- Capital expenditure = 'Purchases of property, plant and equipment (PP&E)' in Cash Flows from Investing Activities.
- Net PP&E = 'Property, plant and equipment - net' on the Balance Sheet.
- Only return FOUND if the exact requested fiscal year, segment, and line item are explicitly shown. Otherwise return INSUFFICIENT_EVIDENCE.
- Do NOT convert units; report the raw table unit.

Return ONLY valid JSON:
{{
  "status": "FOUND" or "INSUFFICIENT_EVIDENCE",
  "exact_line_item_name": "...",
  "raw_value": "...",
  "source_unit": "USD millions",
  "source_page": {chunk['page_no']}
}}

Table Context:
{chunk['text']}

Question: {question}
JSON:"""

    t0 = time.time()
    resp = ollama.chat(
        model=SLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format="json",
        options={"temperature": 0.0},
    )
    elapsed = time.time() - t0
    return resp["message"]["content"].strip(), elapsed


def run_with_fallback(q_text, table_candidates):
    for attempt_idx, chunk in enumerate(table_candidates[:MAX_TABLE_ATTEMPTS], start=1):
        raw_out, secs = query_single_table(chunk, q_text)
        print(f"  Attempt {attempt_idx} (Page {chunk['page_no']}, {secs:.1f}s) -> {raw_out.replace(chr(10), ' ')}")
        try:
            parsed = json.loads(raw_out)
        except json.JSONDecodeError:
            print("    Gate: FAIL (Invalid JSON) -> trying next candidate...")
            continue

        if parsed.get("status") != "FOUND":
            print("    Gate: ABSTAINED on this table -> trying next candidate...")
            continue

        ok, reason = verify_row_grounding(parsed, chunk)
        if ok:
            final_val = convert_to_target_unit(parsed.get("raw_value", ""), parsed.get("source_unit", ""), q_text)
            print(f"    Gate: PASS -> {reason}")
            return "ANSWERED", final_val, chunk["page_no"]
        else:
            print(f"    Gate: FAIL ({reason}) -> hallucination blocked, trying next candidate...")

    return "ABSTAINED", "INSUFFICIENT_EVIDENCE", None


def main():
    with open(QA_PATH, "r", encoding="utf-8") as f:
        qa_data = json.load(f)
    answerable = [
        q for q in qa_data
        if q["pdf_file"] == "3M_2018_10K.pdf"
        and any(55 <= (e["evidence_page_num"] + 1) <= 65 for e in q.get("evidence", []))
    ]
    unanswerable = [
        {
            "financebench_id": "UNANS_001",
            "question": "What was 3M's FY2019 capital expenditure amount (in USD millions) for the Health Care segment?",
            "answer": "INSUFFICIENT_EVIDENCE",
            "evidence": [],
        },
        {
            "financebench_id": "UNANS_002",
            "question": "What was 3M's FY2018 total advertising spend in Europe based on the cash flow statement?",
            "answer": "INSUFFICIENT_EVIDENCE",
            "evidence": [],
        },
    ]

    with open(DOCLING_CACHE, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    id_to_chunk = {c["chunk_id"]: c for c in chunks}
    ids = [c["chunk_id"] for c in chunks]
    texts = [c["text"] for c in chunks]

    embedder = SentenceTransformer(EMBED_MODEL_NAME)
    embs = embedder.encode(texts, normalize_embeddings=True).tolist()
    client = chromadb.Client()
    col = client.create_collection(name="abstain_gate")
    col.add(ids=ids, documents=texts, embeddings=embs)
    bm25 = BM25Okapi([tokenize_clean(t) for t in texts])

    for q in answerable + unanswerable:
        q_text = q["question"]
        gold_pages = [e["evidence_page_num"] + 1 for e in q.get("evidence", [])]
        print("=" * 80)
        print(f"[{q['financebench_id']}] Gold: {q['answer']} | Gold Page(s): {gold_pages}")
        print(f"Q: {q_text}")

        q_emb = embedder.encode([q_text], normalize_embeddings=True).tolist()
        dense_ids = col.query(query_embeddings=q_emb, n_results=min(15, len(chunks)))["ids"][0]
        bm25_scores = bm25.get_scores(tokenize_clean(q_text))
        bm25_ranked = sorted(range(len(ids)), key=lambda i: bm25_scores[i], reverse=True)[:15]
        bm25_ids = [ids[i] for i in bm25_ranked]
        rrf_ids = [d for d, _ in weighted_rrf([dense_ids, bm25_ids], [0.75, 0.25], k=RRF_K)]

        table_candidates = [id_to_chunk[cid] for cid in rrf_ids if id_to_chunk[cid]["chunk_type"] == "table"]
        print(f"Ranked Table Pages: {[c['page_no'] for c in table_candidates[:MAX_TABLE_ATTEMPTS]]}")

        status, answer, src_page = run_with_fallback(q_text, table_candidates)
        print(f"FINAL RESULT -> Status: {status} | Answer: {answer} | Page: {src_page}")


if __name__ == "__main__":
    main()