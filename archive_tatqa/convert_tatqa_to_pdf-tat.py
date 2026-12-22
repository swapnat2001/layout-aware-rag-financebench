import json
import os
from fpdf import FPDF

INPUT_JSON = os.path.join("data", "raw", "tatqa_dataset_dev.json")
OUTPUT_PDF_DIR = os.path.join("data", "processed_pdfs")
ANSWER_KEY_FILE = os.path.join("data", "tatqa_answer_key.json")
NUM_DOCS_TO_CONVERT = 5  # Increase to 150 later for full benchmark evaluation

os.makedirs(OUTPUT_PDF_DIR, exist_ok=True)


class FinancialReportPDF(FPDF):

  def header(self):
    self.set_font("Helvetica", "B", 10)
    self.set_text_color(100, 100, 100)
    self.cell(
        0,
        8,
        "CONFIDENTIAL FINANCIAL DISCLOSURE EXTRACT",
        align="R",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    self.ln(2)


def clean_text(text):
  replacements = {
      "\u2013": "-",
      "\u2014": "-",
      "\u2018": "'",
      "\u2019": "'",
      "\u201c": '"',
      "\u201d": '"',
      "\u2022": "*",
  }
  for k, v in replacements.items():
    text = text.replace(k, v)
  return text.encode("latin-1", "replace").decode("latin-1")


with open(INPUT_JSON, "r", encoding="utf-8") as f:
  dataset = json.load(f)

answer_key = []

for idx, item in enumerate(dataset[:NUM_DOCS_TO_CONVERT]):
  doc_uid = item["table"]["uid"]
  pdf_filename = f"doc_{idx+1:03d}_{doc_uid[:8]}.pdf"
  pdf_path = os.path.join(OUTPUT_PDF_DIR, pdf_filename)

  pdf = FinancialReportPDF()
  pdf.add_page()
  pdf.set_auto_page_break(auto=True, margin=15)

  # 1. Render Narrative Paragraphs
  pdf.set_font("Helvetica", "B", 12)
  pdf.set_text_color(10, 37, 64)
  pdf.cell(
      0,
      8,
      "Financial Overview & Commentary",
      new_x="LMARGIN",
      new_y="NEXT",
  )
  pdf.ln(2)

  pdf.set_font("Helvetica", "", 10)
  pdf.set_text_color(0, 0, 0)
  for para in item["paragraphs"]:
    text = clean_text(para["text"])
    pdf.multi_cell(0, 6, text)
    pdf.ln(3)

  pdf.ln(4)

  # 2. Render Financial Table
  pdf.set_font("Helvetica", "B", 12)
  pdf.set_text_color(10, 37, 64)
  pdf.cell(
      0,
      8,
      "Consolidated Financial Schedule",
      new_x="LMARGIN",
      new_y="NEXT",
  )
  pdf.ln(2)

  table_data = item["table"]["table"]
  if table_data:
    num_cols = max(len(row) for row in table_data)
    col_width = (pdf.w - 20) / max(num_cols, 1)

    for r_idx, row in enumerate(table_data):
      if r_idx < 2:
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.set_fill_color(230, 236, 245)
        fill = True
      else:
        pdf.set_font("Helvetica", "", 8.5)
        fill = False

      for c_idx in range(num_cols):
        cell_val = clean_text(str(row[c_idx])) if c_idx < len(row) else ""
        cell_val = (cell_val[:32] + "..") if len(cell_val) > 34 else cell_val
        align = "L" if c_idx == 0 else "R"
        pdf.cell(col_width, 7, cell_val, border=1, align=align, fill=fill)
      pdf.ln()

  pdf.output(pdf_path)

  # 3. Save Questions & Ground Truth to Answer Key
  for q in item["questions"]:
    answer_key.append({
        "pdf_file": pdf_filename,
        "doc_uid": doc_uid,
        "question_uid": q["uid"],
        "question": q["question"],
        "ground_truth_answer": q["answer"],
        "scale": q.get("scale", ""),
        "answer_type": q.get("answer_type", ""),
        "answer_from": q.get("answer_from", ""),
        "rel_paragraphs": q.get("rel_paragraphs", []),
        "derivation": q.get("derivation", ""),
    })

with open(ANSWER_KEY_FILE, "w", encoding="utf-8") as f:
  json.dump(answer_key, f, indent=2)

print(f"Success: Converted {NUM_DOCS_TO_CONVERT} PDFs into '{OUTPUT_PDF_DIR}'")
print(f"Success: Saved {len(answer_key)} ground-truth Q&A pairs to '{ANSWER_KEY_FILE}'")