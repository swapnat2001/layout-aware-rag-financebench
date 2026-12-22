import json
import os
from docling.document_converter import DocumentConverter
import ollama

PDF_DIR = os.path.join("data", "raw_pdfs")
QA_PATH = os.path.join("data", "financebench_qa.json")

with open(QA_PATH, "r", encoding="utf-8") as f:
  qa_data = json.load(f)

# Find the first QA item whose PDF we downloaded locally
downloaded_pdfs = set(os.listdir(PDF_DIR))
sample_qa = next(
    item for item in qa_data if item["pdf_file"] in downloaded_pdfs
)

pdf_path = os.path.join(PDF_DIR, sample_qa["pdf_file"])
# FinanceBench evidence pages are 0-indexed; Docling page_range is 1-indexed
evidence_list = sample_qa.get("evidence", [])
target_page = (evidence_list[0]["evidence_page_num"] + 1) if evidence_list else 1

print(f"1. Parsing '{sample_qa['pdf_file']}' (Page {target_page}) with Docling...")
converter = DocumentConverter()
result = converter.convert(pdf_path, page_range=(target_page, target_page))
doc = result.document

markdown_text = doc.export_to_markdown()
print("\n--- EXTRACTED MARKDOWN (REAL 10-K PAGE) ---")
print(markdown_text[:2500])  # Preview first 2500 chars

print("\n--- EXTRACTED TABLE BOUNDING BOXES ---")
for idx, table in enumerate(doc.tables):
  if table.prov:
    prov = table.prov[0]
    print(f"Table {idx+1} | Page: {prov.page_no} | BBox: {prov.bbox}")

print("\n2. Testing Local SLM (qwen2.5:3b) on Real Filing...")
print(f"Question: {sample_qa['question']}")
print(f"Gold Answer: {sample_qa['answer']}")


unanswerable_question = (
    "What was 3M's FY2019 capital expenditure amount (in USD millions) "
    "for the Health Care segment based on the cash flow statement?"
)
prompt = f"""Answer the financial question strictly using the provided 10-K filing extract. Pay close attention to units (e.g., in millions). If the answer is not present, reply 'INSUFFICIENT_EVIDENCE'.

Context:
{markdown_text}

# Question: {sample_qa['question']}

Answer:"""


# Question: {unanswerable_question}
# prompt = f"""Answer the financial question strictly using the provided 10-K filing extract. Pay close attention to units (e.g., in millions). 
# Note: In cash flow statements, 'Purchases of property, plant and equipment (PP&E)' is Capital Expenditure, and numbers in parentheses like (1,577) represent cash outflows (expenditures).
# If the answer is not present, reply 'INSUFFICIENT_EVIDENCE'.

# Context:
# {markdown_text}

# Question: {sample_qa['question']}
# Answer:"""
response = ollama.chat(
    model="qwen2.5:3b",
    messages=[{"role": "user", "content": prompt}],
)

print(f"Qwen2.5-3B Output: {response['message']['content']}")