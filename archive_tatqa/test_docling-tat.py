
import json
import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
from docling.document_converter import DocumentConverter
import ollama

PDF_DIR = os.path.join("data", "processed_pdfs")
ANSWER_KEY_PATH = os.path.join("data", "tatqa_answer_key.json")

# 1. Pick the first generated PDF
pdf_files = sorted(os.listdir(PDF_DIR))
sample_pdf_name = pdf_files[0]
sample_pdf_path = os.path.join(PDF_DIR, sample_pdf_name)

print(f"1. Parsing PDF with Docling: {sample_pdf_name} ...")
converter = DocumentConverter()
result = converter.convert(sample_pdf_path)
doc = result.document

# 2. Export layout-preserved Markdown & check bounding boxes
markdown_text = doc.export_to_markdown()
print("\n--- EXTRACTED MARKDOWN ---")
print(markdown_text)

print("\n--- EXTRACTED TABLE BOUNDING BOXES ---")
for idx, table in enumerate(doc.tables):
  if table.prov:
    prov = table.prov[0]
    print(f"Table {idx+1} | Page: {prov.page_no} | BBox: {prov.bbox}")

# 3. Load matching ground-truth question & test local Qwen2.5-3B
with open(ANSWER_KEY_PATH, "r", encoding="utf-8") as f:
  answer_key = json.load(f)

sample_qa = [q for q in answer_key if q["pdf_file"] == sample_pdf_name][0]
question = sample_qa["question"]
expected = sample_qa["ground_truth_answer"]

print("\n2. Testing Local SLM (qwen2.5:3b)...")
print(f"Question: {question}")
print(f"Expected Ground Truth: {expected} (Scale: {sample_qa['scale']})")

prompt = f"""Answer the question strictly using the provided document context. If the answer is not in the context, reply 'INSUFFICIENT_EVIDENCE'.

Context:
{markdown_text}

Question: {question}
Answer:"""

response = ollama.chat(
    model="qwen2.5:3b",
    messages=[{"role": "user", "content": prompt}],
)

print(f"Qwen2.5-3B Output: {response['message']['content']}")