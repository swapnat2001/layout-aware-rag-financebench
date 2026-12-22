import csv
import json
import os
import re
import time
import chromadb
import ollama
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

CACHE_DIR = os.path.join("data", "parsed_cache")
CHROMA_DIR = os.path.join("data", "chroma_db")
COLLECTION_NAME = "financebench_docling"
QA_PATH = os.path.join("data", "financebench_qa.json")
RESULTS_CSV = os.path.join("data", "results_all_11.csv")

TARGET_DOCS = [
    "3M_2018_10K",
    "3M_2022_10K",
    "3M_2023Q2_10Q",
    "ACTIVISIONBLIZZARD_2019_10K",
    "ADOBE_2015_10K",
]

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
            expanded += " " + repl
    return expanded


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
            return True, f"Verified on Page {chunk['page_no']}: {row.strip()[:90]}"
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
- Net PP&E / Net PPNE = 'Property, plant and equipment - net' on the Balance Sheet.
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
    return resp["message"]["content"].strip(), time.time() - t0


def run_with_fallback(q_text, table_candidates):
    hallucinations_blocked = 0
    total_secs = 0.0
    for attempt_idx, chunk in enumerate(table_candidates[:MAX_TABLE_ATTEMPTS], start=1):
        raw_out, secs = query_single_table(chunk, q_text)
        total_secs += secs
        print(f"  Attempt {attempt_idx} (p{chunk['page_no']}, {secs:.1f}s) -> {raw_out.replace(chr(10), ' ')}")
        try:
            parsed = json.loads(raw_out)
        except json.JSONDecodeError:
            print("    Gate: FAIL (Invalid JSON)")
            continue

        if parsed.get("status") != "FOUND":
            print("    Gate: ABSTAINED on this table")
            continue

        ok, reason = verify_row_grounding(parsed, chunk)
        if ok:
            final_val = convert_to_target_unit(parsed.get("raw_value", ""), parsed.get("source_unit", ""), q_text)
            print(f"    Gate: PASS -> {reason}")
            return "ANSWERED", final_val, chunk["page_no"], attempt_idx, hallucinations_blocked, total_secs
        hallucinations_blocked += 1
        print(f"    Gate: FAIL ({reason}) -> hallucination blocked")

    return "ABSTAINED", "INSUFFICIENT_EVIDENCE", None, min(MAX_TABLE_ATTEMPTS, len(table_candidates)), hallucinations_blocked, total_secs


def compute_first_hit_rank(ranked_pages, gold_pages):
    for idx, p in enumerate(ranked_pages, start=1):
        if p in gold_pages:
            return idx
    return None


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
        tables = [c for c in chunks if c["chunk_type"] == "table"]
        doc_table_ids[doc_name] = [c["chunk_id"] for c in tables]
        doc_id_to_chunk[doc_name] = {c["chunk_id"]: c for c in tables}
        doc_bm25[doc_name] = BM25Okapi([tokenize_clean(c["text"]) for c in tables])
        print(f"  {doc_name}: {len(tables)} tables ready")

    embedder = SentenceTransformer(EMBED_MODEL_NAME)

    with open(QA_PATH, "r", encoding="utf-8") as f:
        qa_data = json.load(f)
    eval_qs = [q for q in qa_data if q["doc_name"] in TARGET_DOCS]
    print(f"\nEvaluating {len(eval_qs)} matched FinanceBench QAs across {len(TARGET_DOCS)} filings...\n")

    results = []
    for i, q in enumerate(eval_qs, start=1):
        doc_name = q["doc_name"]
        q_text = q["question"]
        q_expanded = expand_financial_query(q_text)
        gold_pages = sorted({e["evidence_page_num"] + 1 for e in q.get("evidence", [])})

        print("=" * 80)
        print(f"[{i}/{len(eval_qs)}] {q['financebench_id']} | Doc: {doc_name} | Gold Page(s): {gold_pages}")
        print(f"Gold Answer: {q['answer']}")
        print(f"Q: {q_text}")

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

        rrf_ids = [d for d, _ in weighted_rrf([dense_ids, bm25_ids], [0.75, 0.25], k=RRF_K)]
        id_map = doc_id_to_chunk[doc_name]
        table_candidates = [id_map[cid] for cid in rrf_ids]
        ranked_pages = [c["page_no"] for c in table_candidates]
        first_rank = compute_first_hit_rank(ranked_pages, gold_pages)

        print(f"Top-5 RRF Tables: {ranked_pages[:5]} | First Gold Hit Rank: {first_rank}")

        status, answer, src_page, attempts, blocked, secs = run_with_fallback(q_text, table_candidates)
        print(f"FINAL -> {status} | {answer} | Page: {src_page} | Blocked: {blocked} | Time: {secs:.1f}s")

        results.append({
            "financebench_id": q["financebench_id"],
            "doc_name": doc_name,
            "gold_pages": str(gold_pages),
            "first_gold_rank": first_rank if first_rank is not None else "",
            "top5_pages": str(ranked_pages[:5]),
            "status": status,
            "pred_page": src_page if src_page is not None else "",
            "pred_answer": answer,
            "gold_answer": q["answer"],
            "attempts": attempts,
            "hallucinations_blocked": blocked,
            "latency_sec": round(secs, 2),
        })

    # Write CSV
    fieldnames = list(results[0].keys())
    with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    # Aggregate Retrieval Summary
    n = len(results)
    r1 = sum(1 for r in results if r["first_gold_rank"] != "" and int(r["first_gold_rank"]) <= 1)
    r3 = sum(1 for r in results if r["first_gold_rank"] != "" and int(r["first_gold_rank"]) <= 3)
    r5 = sum(1 for r in results if r["first_gold_rank"] != "" and int(r["first_gold_rank"]) <= 5)
    mrr = sum((1.0 / int(r["first_gold_rank"])) for r in results if r["first_gold_rank"] != "") / n
    total_blocked = sum(r["hallucinations_blocked"] for r in results)
    n_answered = sum(1 for r in results if r["status"] == "ANSWERED")

    print("\n" + "=" * 80)
    print(f"BENCHMARK SUMMARY (n={n} matched QAs across {len(TARGET_DOCS)} filings)")
    print(f"  Retrieval Recall@1: {r1}/{n} ({100*r1/n:.1f}%)")
    print(f"  Retrieval Recall@3: {r3}/{n} ({100*r3/n:.1f}%)")
    print(f"  Retrieval Recall@5: {r5}/{n} ({100*r5/n:.1f}%)")
    print(f"  MRR:                {mrr:.3f}")
    print(f"  Answered:           {n_answered}/{n} | Abstained: {n - n_answered}/{n}")
    print(f"  Hallucinations Blocked by Row-Grounding Gate: {total_blocked}")
    print(f"  Saved CSV -> {RESULTS_CSV}")


if __name__ == "__main__":
    main()