import json
import os
import time
import pymupdf  # Replaces deprecated 'fitz'
from docling.document_converter import DocumentConverter
from docling_core.types.doc import TableItem, TextItem

PDF_DIR = os.path.join("data", "raw_pdfs")
CACHE_DIR = os.path.join("data", "parsed_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

# Start with 1 filing to measure CPU runtime & inspect output cleanly
TARGET_PDF = "3M_2018_10K.pdf"
# Quick sanity check: (55, 65) parses 11 pages in ~15-30s. Set to None for all 160 pages.
PAGE_RANGE = (55, 65)


def extract_bbox_dict(prov_list):
    if not prov_list:
        return None
    p = prov_list[0]
    return {
        "page_no": p.page_no,
        "l": round(p.bbox.l, 2),
        "t": round(p.bbox.t, 2),
        "r": round(p.bbox.r, 2),
        "b": round(p.bbox.b, 2),
        "coord_origin": str(p.bbox.coord_origin),
    }


def parse_naive_pymupdf(pdf_path, doc_name, page_range=None, chunk_chars=1800, overlap=200):
    """Baseline 1D flat-text extraction with fixed character windows (no table schema, no BBox)."""
    start = time.time()
    chunks = []
    chunk_idx = 0

    with pymupdf.open(pdf_path) as doc:
        p_start = page_range[0] - 1 if page_range else 0
        p_end = page_range[1] if page_range else len(doc)

        for p_idx in range(p_start, p_end):
            page_no = p_idx + 1
            raw_text = doc[p_idx].get_text("text").strip()
            if not raw_text:
                continue

            step = max(chunk_chars - overlap, 1)
            for pos in range(0, len(raw_text), step):
                piece = raw_text[pos : pos + chunk_chars].strip()
                if len(piece) < 25:
                    continue
                chunks.append({
                    "chunk_id": f"{doc_name}_naive_{chunk_idx}",
                    "doc_name": doc_name,
                    "chunk_type": "flat_text",
                    "section_header": None,
                    "page_no": page_no,
                    "bbox": None,
                    "text": piece,
                })
                chunk_idx += 1

    elapsed = time.time() - start
    return chunks, elapsed


def parse_docling_layout(pdf_path, doc_name, page_range=None):
    """Layout-aware extraction preserving Markdown tables, section headers, and 2D BBoxes."""
    start = time.time()
    converter = DocumentConverter()
    if page_range:
        result = converter.convert(pdf_path, page_range=page_range)
    else:
        result = converter.convert(pdf_path)

    doc = result.document
    chunks = []
    chunk_idx = 0
    current_section = "General"

    for item, _level in doc.iterate_items():
        if isinstance(item, TextItem):
            label_str = str(getattr(item, "label", "")).lower()
            text = item.text.strip()
            if not text:
                continue
            if "section_header" in label_str or "title" in label_str:
                current_section = text
                continue
            if len(text) < 25:
                continue

            bbox = extract_bbox_dict(getattr(item, "prov", []))
            page_no = bbox["page_no"] if bbox else None
            chunks.append({
                "chunk_id": f"{doc_name}_txt_{chunk_idx}",
                "doc_name": doc_name,
                "chunk_type": "narrative",
                "section_header": current_section,
                "page_no": page_no,
                "bbox": bbox,
                "text": f"[Section: {current_section}] {text}",
            })
            chunk_idx += 1

        elif isinstance(item, TableItem):
            md_table = item.export_to_markdown(doc=doc).strip()
            if not md_table:
                continue

            bbox = extract_bbox_dict(getattr(item, "prov", []))
            page_no = bbox["page_no"] if bbox else None
            chunks.append({
                "chunk_id": f"{doc_name}_tbl_{chunk_idx}",
                "doc_name": doc_name,
                "chunk_type": "table",
                "section_header": current_section,
                "page_no": page_no,
                "bbox": bbox,
                "text": f"[Table | Section: {current_section} | Page: {page_no}]\n{md_table}",
            })
            chunk_idx += 1

    elapsed = time.time() - start
    return chunks, elapsed


def check_page60_signal(chunks, label):
    """Sanity check: verify whether FY2018 PP&E value '(1,577)' survives parsing on Page 60."""
    p60 = [c for c in chunks if c["page_no"] == 60]
    found_ppe = [c for c in p60 if "(1,577)" in c["text"] and "2018" in c["text"]]
    print(f"  [{label}] Page 60 chunks: {len(p60)} | Chunks with both '2018' & '(1,577)': {len(found_ppe)}")
    if found_ppe:
        sample = found_ppe[0]
        print(f"    -> Type: {sample['chunk_type']} | Has BBox: {sample['bbox'] is not None} | Header: {sample['section_header']}")


def main():
    doc_name = os.path.splitext(TARGET_PDF)[0]
    pdf_path = os.path.join(PDF_DIR, TARGET_PDF)
    suffix = f"_p{PAGE_RANGE[0]}-{PAGE_RANGE[1]}" if PAGE_RANGE else "_full"

    naive_out = os.path.join(CACHE_DIR, f"{doc_name}{suffix}_naive.json")
    docling_out = os.path.join(CACHE_DIR, f"{doc_name}{suffix}_docling.json")

    print(f"1. Running Naive PyMuPDF baseline on {TARGET_PDF} (range={PAGE_RANGE})...")
    naive_chunks, naive_t = parse_naive_pymupdf(pdf_path, doc_name, page_range=PAGE_RANGE)
    with open(naive_out, "w", encoding="utf-8") as f:
        json.dump(naive_chunks, f, indent=2, ensure_ascii=False)
    print(f"   Saved {len(naive_chunks)} chunks in {naive_t:.2f}s -> {naive_out}")

    print(f"2. Running Docling layout parser on {TARGET_PDF} (range={PAGE_RANGE})...")
    docling_chunks, docling_t = parse_docling_layout(pdf_path, doc_name, page_range=PAGE_RANGE)
    with open(docling_out, "w", encoding="utf-8") as f:
        json.dump(docling_chunks, f, indent=2, ensure_ascii=False)
    n_tables = sum(1 for c in docling_chunks if c["chunk_type"] == "table")
    print(f"   Saved {len(docling_chunks)} chunks ({n_tables} tables) in {docling_t:.2f}s -> {docling_out}")

    print("\n--- PAGE 60 NUMERIC/SIGN PRESERVATION CHECK ---")
    check_page60_signal(naive_chunks, "Naive PyMuPDF")
    check_page60_signal(docling_chunks, "Docling Layout")


if __name__ == "__main__":
    main()