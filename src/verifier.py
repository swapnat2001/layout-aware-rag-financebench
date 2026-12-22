# qwen2.5:3b Extraction, Row-Grounding Gate & Fallback
import json
import re
import time
import ollama

from src.retriever import tokenize_clean

DEFAULT_SLM_MODEL = "qwen2.5:3b"


def verify_row_grounding(parsed_json, chunk):
    """Verify that the extracted line item label and numeric value share a row in the source table."""
    line_item = str(parsed_json.get("exact_line_item_name", "")).strip()
    raw_val = str(parsed_json.get("raw_value", "")).strip()
    num_only = re.sub(r"[^0-9.]", "", raw_val)

    if not line_item or not num_only:
        return False, "Missing line item or numeric value"

    key_words = []
    for word in tokenize_clean(line_item):
        if len(word) >= 3:
            key_words.append(word)

    if not key_words:
        return False, "No verifiable keywords in extracted line item"

    for row in chunk["text"].splitlines():
        row_lower = row.lower()
        row_no_commas = re.sub(r",", "", row_lower)
        if num_only not in row_no_commas:
            continue

        overlap = 0
        for word in key_words:
            if word in row_lower:
                overlap = overlap + 1

        if (overlap / len(key_words)) >= 0.5:
            preview = row.strip()[:100]
            return True, f"Verified on Page {chunk['page_no']}: {preview}"

    return False, f"'{line_item}' + '{raw_val}' not found on same row of Page {chunk['page_no']}"


def convert_to_target_unit(raw_value_str, source_unit, question):
    """Deterministically normalize table numbers (e.g., millions -> billions) outside the SLM."""
    val_str = re.sub(r"[^0-9.]", "", str(raw_value_str))
    if not val_str:
        return None

    val = float(val_str)
    q_lower = question.lower()
    unit_lower = str(source_unit).lower()

    if "billion" in q_lower and "million" in unit_lower:
        return f"${val / 1000:.3f}B (from {val:,.0f} million)"

    return f"${val:,.2f} ({source_unit})"


def query_single_table(chunk, question, model_name=DEFAULT_SLM_MODEL):
    """Prompt local Ollama SLM to extract a single table line item as strict JSON."""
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
    response = ollama.chat(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        format="json",
        options={"temperature": 0.0},
    )
    elapsed = time.time() - t0
    return response["message"]["content"].strip(), elapsed


def extract_with_fallback(
    question,
    table_candidates,
    max_attempts=3,
    model_name=DEFAULT_SLM_MODEL,
):
    """Run single-table extraction with Row-Grounding Gate, falling back across top candidates."""
    hallucinations_blocked = 0
    total_secs = 0.0
    attempts = []

    limit = min(max_attempts, len(table_candidates))
    for attempt_idx in range(limit):
        chunk = table_candidates[attempt_idx]
        raw_out, secs = query_single_table(chunk, question, model_name=model_name)
        total_secs = total_secs + secs

        record = {
            "attempt": attempt_idx + 1,
            "page_no": chunk["page_no"],
            "latency_sec": round(secs, 2),
            "raw_json": raw_out,
            "gate_result": "",
            "reason": "",
        }

        try:
            parsed = json.loads(raw_out)
        except json.JSONDecodeError:
            record["gate_result"] = "FAIL_JSON"
            record["reason"] = "Invalid JSON output"
            attempts.append(record)
            continue

        if parsed.get("status") != "FOUND":
            record["gate_result"] = "ABSTAIN"
            record["reason"] = "Model reported INSUFFICIENT_EVIDENCE for this table"
            attempts.append(record)
            continue

        ok, reason = verify_row_grounding(parsed, chunk)
        if ok:
            final_answer = convert_to_target_unit(
                parsed.get("raw_value", ""),
                parsed.get("source_unit", ""),
                question,
            )
            record["gate_result"] = "PASS"
            record["reason"] = reason
            attempts.append(record)
            return {
                "status": "ANSWERED",
                "answer": final_answer,
                "source_page": chunk["page_no"],
                "source_chunk": chunk,
                "hallucinations_blocked": hallucinations_blocked,
                "latency_sec": round(total_secs, 2),
                "attempts": attempts,
            }

        hallucinations_blocked = hallucinations_blocked + 1
        record["gate_result"] = "FAIL_GROUNDING"
        record["reason"] = reason
        attempts.append(record)

    return {
        "status": "ABSTAINED",
        "answer": "INSUFFICIENT_EVIDENCE",
        "source_page": None,
        "source_chunk": None,
        "hallucinations_blocked": hallucinations_blocked,
        "latency_sec": round(total_secs, 2),
        "attempts": attempts,
    }