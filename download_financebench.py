import json
import os
import urllib.request
from datasets import load_dataset

PDF_DIR = os.path.join("data", "raw_pdfs")
QA_OUTPUT_PATH = os.path.join("data", "financebench_qa.json")
NUM_PDFS_TO_DOWNLOAD = 5  # Increase later once you verify the pipeline

os.makedirs(PDF_DIR, exist_ok=True)

print("1. Loading FinanceBench QA dataset from Hugging Face...")
dataset = load_dataset("PatronusAI/financebench", split="train")

qa_records = []
unique_docs = []

for row in dataset:
  doc_name = row["doc_name"]
  if doc_name not in unique_docs:
    unique_docs.append(doc_name)

  qa_records.append({
      "financebench_id": row["financebench_id"],
      "company": row["company"],
      "doc_name": doc_name,
      "pdf_file": f"{doc_name}.pdf",
      "question": row["question"],
      "answer": row["answer"],
      "justification": row.get("justification", ""),
      "evidence": row.get("evidence", []),
  })

with open(QA_OUTPUT_PATH, "w", encoding="utf-8") as f:
  json.dump(qa_records, f, indent=2)

print(
    f"Saved {len(qa_records)} QA pairs across {len(unique_docs)} unique filings"
    f" to '{QA_OUTPUT_PATH}'."
)

print(
    f"\n2. Downloading first {NUM_PDFS_TO_DOWNLOAD} native SEC PDFs into"
    f" '{PDF_DIR}'..."
)
base_pdf_url = (
    "https://raw.githubusercontent.com/patronus-ai/financebench/main/pdfs"
)

for doc_name in unique_docs[:NUM_PDFS_TO_DOWNLOAD]:
  pdf_filename = f"{doc_name}.pdf"
  dest_path = os.path.join(PDF_DIR, pdf_filename)
  url = f"{base_pdf_url}/{pdf_filename}"

  if os.path.exists(dest_path):
    print(f"  [Skipped] {pdf_filename} already exists.")
    continue

  try:
    print(f"  Downloading {pdf_filename} ...")
    urllib.request.urlretrieve(url, dest_path)
    print(f"  [OK] Saved {pdf_filename}")
  except Exception as e:
    print(f"  [Failed] Could not download {pdf_filename}: {e}")