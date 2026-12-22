import json
import os
import fitz  # PyMuPDF

PDF_DIR = os.path.join("data", "raw_pdfs")
QA_PATH = os.path.join("data", "financebench_qa.json")

with open(QA_PATH, "r", encoding="utf-8") as f:
    qa_data = json.load(f)

downloaded_pdfs = sorted(f for f in os.listdir(PDF_DIR) if f.endswith(".pdf"))
print(f"Total QA entries in JSON: {len(qa_data)}")
print(f"Downloaded PDFs ({len(downloaded_pdfs)}):")

total_pages = 0
for pdf_file in downloaded_pdfs:
    path = os.path.join(PDF_DIR, pdf_file)
    with fitz.open(path) as doc:
        n_pages = len(doc)
    total_pages += n_pages
    matched_qs = [q for q in qa_data if q["pdf_file"] == pdf_file]
    print(f"  - {pdf_file:<30} | Pages: {n_pages:>3} | Matched QAs: {len(matched_qs)}")
    for q in matched_qs:
        ev_pages = [e["evidence_page_num"] + 1 for e in q.get("evidence", [])]
        print(f"      [{q['financebench_id']}] Page(s) {ev_pages}: {q['question'][:85]}...")

print(f"\nTotal pages across downloaded PDFs: {total_pages}")