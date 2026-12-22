import csv
import json
import os
import time
import pymupdf
from docling.document_converter import DocumentConverter
from docling_core.types.doc import TableItem, TextItem

DEFAULT_CACHE_DIR = os.path.join("data", "parsed_cache")


def extract_bbox_dict(prov_list):
    """Extract normalized 2D bounding-box provenance from the first Docling provenance entry."""
    if not prov_list:
        return None

    prov = prov_list[0]
    return {
        "page_no": prov.page_no,
        "l": round(prov.bbox.l, 2),
        "t": round(prov.bbox.t, 2),
        "r": round(prov.bbox.r, 2),
        "b": round(prov.bbox.b, 2),
        "coord_origin": str(prov.bbox.coord_origin),
    }


def extract_chunks_from_doc(doc, doc_name, start_section="General"):
    """Walk Docling items in reading order and separate narrative text from Markdown tables."""
    chunks = []
    current_section = start_section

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
            page_no = bbox["page_no"] if bbox is not None else None
            chunks.append({
                "doc_name": doc_name,
                "chunk_type": "narrative",
                "section_header": current_section,
                "page_no": page_no,
                "bbox": bbox,
                "text": f"[Section: {current_section}] {text}",
            })

        elif isinstance(item, TableItem):
            md_table = item.export_to_markdown(doc=doc).strip()
            if not md_table:
                continue

            bbox = extract_bbox_dict(getattr(item, "prov", []))
            page_no = bbox["page_no"] if bbox is not None else None
            chunks.append({
                "doc_name": doc_name,
                "chunk_type": "table",
                "section_header": current_section,
                "page_no": page_no,
                "bbox": bbox,
                "text": f"[Table | Section: {current_section} | Page: {page_no}]\n{md_table}",
            })

    return chunks, current_section


def save_timing_log(timing_rows, csv_path):
    """Write per-batch parsing timing metrics to CSV."""
    fieldnames = ["batch", "pages", "status", "elapsed_sec", "sec_per_page", "chunks", "tables"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in timing_rows:
            writer.writerow(row)


def parse_pdf_with_checkpoints(
    pdf_path,
    doc_name,
    cache_dir=DEFAULT_CACHE_DIR,
    batch_size=5,
    converter=None,
):
    """Parse a PDF in resumable page batches and return merged chunks with stable chunk IDs."""
    ckpt_dir = os.path.join(cache_dir, f"checkpoints_{doc_name}")
    timing_csv = os.path.join(cache_dir, f"timing_{doc_name}.csv")
    os.makedirs(ckpt_dir, exist_ok=True)

    with pymupdf.open(pdf_path) as pdf:
        total_pages = len(pdf)

    batches = []
    for start in range(1, total_pages + 1, batch_size):
        end = min(start + batch_size - 1, total_pages)
        batches.append((start, end))

    batch_times = []
    timing_rows = []
    current_section = "General"
    all_chunks = []

    for b_idx, (p_start, p_end) in enumerate(batches, start=1):
        n_pages = p_end - p_start + 1
        ckpt_file = os.path.join(ckpt_dir, f"pages_{p_start:03d}_{p_end:03d}.json")

        if os.path.exists(ckpt_file):
            with open(ckpt_file, "r", encoding="utf-8") as f:
                saved = json.load(f)
            batch_chunks = saved["chunks"]
            current_section = saved.get("last_section", current_section)
            dt = saved.get("elapsed_sec")

            n_tables = 0
            for c in batch_chunks:
                if c["chunk_type"] == "table":
                    n_tables = n_tables + 1

            all_chunks.extend(batch_chunks)
            timing_rows.append({
                "batch": b_idx,
                "pages": f"{p_start}-{p_end}",
                "status": "resumed",
                "elapsed_sec": round(dt, 2) if dt is not None else "",
                "sec_per_page": round(dt / n_pages, 2) if dt is not None else "",
                "chunks": len(batch_chunks),
                "tables": n_tables,
            })
            save_timing_log(timing_rows, timing_csv)
            continue

        if converter is None:
            converter = DocumentConverter()

        t0 = time.time()
        result = converter.convert(pdf_path, page_range=(p_start, p_end))
        batch_chunks, current_section = extract_chunks_from_doc(
            result.document,
            doc_name,
            start_section=current_section,
        )
        dt = time.time() - t0
        batch_times.append(dt)

        with open(ckpt_file, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "chunks": batch_chunks,
                    "last_section": current_section,
                    "elapsed_sec": round(dt, 2),
                },
                f,
                indent=2,
                ensure_ascii=False,
            )

        all_chunks.extend(batch_chunks)
        n_tables = 0
        for c in batch_chunks:
            if c["chunk_type"] == "table":
                n_tables = n_tables + 1

        timing_rows.append({
            "batch": b_idx,
            "pages": f"{p_start}-{p_end}",
            "status": "parsed",
            "elapsed_sec": round(dt, 2),
            "sec_per_page": round(dt / n_pages, 2),
            "chunks": len(batch_chunks),
            "tables": n_tables,
        })
        save_timing_log(timing_rows, timing_csv)

    for idx, chunk in enumerate(all_chunks):
        prefix = "tbl" if chunk["chunk_type"] == "table" else "txt"
        chunk["chunk_id"] = f"{doc_name}_{prefix}_{idx}"

    return all_chunks


def load_cached_chunks(doc_name, cache_dir=DEFAULT_CACHE_DIR):
    """Load merged full Docling JSON chunks from disk."""
    cache_path = os.path.join(cache_dir, f"{doc_name}_full_docling.json")
    with open(cache_path, "r", encoding="utf-8") as f:
        return json.load(f)