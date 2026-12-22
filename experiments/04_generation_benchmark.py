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
TOP_K = 3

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


def extract_numbers(text):
    """Extract numeric tokens (ignoring 4-digit years like 2016-2023) for grounding checks."""
    raw = re.findall(r"\b\d[\d,]*(?:\.\d+)?\b", text)
    cleaned = []
    for n in raw:
        val = n.replace(",", "")
        if re.fullmatch(r"20\d{2}", val):
            continue
        cleaned.append(val)
    return set(cleaned)


def check_numeric_grounding(answer_text, context_text):
    ans_nums = extract_numbers(answer_text)
    ctx_nums = extract_numbers(context_text)
    if not ans_nums:
        return {"grounded_ratio": 1.0, "ungrounded": []}
    ungrounded = sorted(n for n in ans_nums if n not in ctx_nums)
    ratio = (len(ans_nums) - len(ungrounded)) / len(ans_nums)
    return {"grounded_ratio": round(ratio, 2), "ungrounded": ungrounded}


def run_slm(prompt, model=SLM_MODEL):
    t0 = time.time()
    resp = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.0},
    )
    elapsed = time.time() - t0
    return resp["message"]["content"].strip(), elapsed


def build_naive_prompt(context, question):
    return f"""Answer the financial question using the provided context. If not found, say INSUFFICIENT_EVIDENCE.

Context:
{context}

Question: {question}
Answer:"""


def build_schema_prompt(context, question):
    return f"""You are a precise financial analyst. Answer strictly using the provided 10-K filing tables and text.
Rules:
1. Preserve exact units (e.g., USD millions vs. USD billions). Show your unit conversion clearly if converting.
2. In cash flow statements, 'Purchases of property, plant and equipment (PP&E)' is Capital Expenditure, and numbers in parentheses like (1,577) denote cash outflows.
3. On balance sheets, 'PP&E' refers to Property, plant and equipment (net).
4. Copy every source number verbatim and cite the [Page] number it came from.
5. Do NOT guess or fabricate missing figures. If the required evidence is absent, reply ONLY: INSUFFICIENT_EVIDENCE

Context:
{context}

Question: {question}
Answer:"""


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
    col = client.create_collection(name="gen_bench")
    col.add(ids=ids, documents=texts, embeddings=embs)
    bm25 = BM25Okapi([tokenize_clean(t) for t in texts])

    for q in queries:
        q_text = q["question"]
        gold_pages = [e["evidence_page_num"] + 1 for e in q.get("evidence", [])]
        print("=" * 80)
        print(f"Query [{q['financebench_id']}] | Gold Page(s): {gold_pages}")
        print(f"Q: {q_text}")
        print(f"Gold Answer: {q['answer']}")

        # Retrieve top-K using Weighted RRF (75/25)
        q_emb = embedder.encode([q_text], normalize_embeddings=True).tolist()
        dense_ids = col.query(query_embeddings=q_emb, n_results=min(15, len(chunks)))["ids"][0]
        bm25_scores = bm25.get_scores(tokenize_clean(q_text))
        bm25_ranked = sorted(range(len(ids)), key=lambda i: bm25_scores[i], reverse=True)[:15]
        bm25_ids = [ids[i] for i in bm25_ranked]
        rrf_ids = [d for d, _ in weighted_rrf([dense_ids, bm25_ids], [0.75, 0.25], k=RRF_K)][:TOP_K]

        top_chunks = [id_to_chunk[cid] for cid in rrf_ids]
        retrieved_pages = [c["page_no"] for c in top_chunks]
        context = "\n\n---\n\n".join(c["text"] for c in top_chunks)
        print(f"Retrieved Top-{TOP_K} Pages (RRF 75/25): {retrieved_pages}")

        for mode, builder in [("Naive_Prompt", build_naive_prompt), ("Schema_Grounded_Prompt", build_schema_prompt)]:
            ans, secs = run_slm(builder(context, q_text))
            grd = check_numeric_grounding(ans, context)
            print(f"\n[{mode}] ({secs:.1f}s)")
            print(f"  Output: {ans}")
            print(f"  Numeric Grounding: {grd['grounded_ratio']*100:.0f}% | Ungrounded nums: {grd['ungrounded']}")


if __name__ == "__main__":
    main()