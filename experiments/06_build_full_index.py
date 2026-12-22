import csv
import json
import os
import time
import chromadb
import pymupdf
from docling.document_converter import DocumentConverter
from docling_core.types.doc import TableItem, TextItem
from sentence_transformers import SentenceTransformer

PDF_DIR = os.path.join("data", "raw_pdfs")
CACHE_DIR = os.path.join("data", "parsed_cache")
CHROMA_DIR = os.path.join("data", "chroma_db")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(CHROMA_DIR, exist_ok=True)

TARGET_PDF = "3M_2018_10K.pdf"
BATCH_SIZE = 5  # ~40s per checkpoint on CPU (32 batches for 160 pages)
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
COLLECTION_NAME = "financebench_docling"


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


def extract_chunks_from_doc(doc, doc_name, start_section="General"):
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
            page_no = bbox["page_no"] if bbox else None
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
            page_no = bbox["page_no"] if bbox else None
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
    fieldnames = ["batch", "pages", "status", "elapsed_sec", "sec_per_page", "chunks", "tables"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(timing_rows)


def parse_with_checkpoints(pdf_path, doc_name):
    ckpt_dir = os.path.join(CACHE_DIR, f"checkpoints_{doc_name}")
    timing_csv = os.path.join(CACHE_DIR, f"timing_{doc_name}.csv")
    os.makedirs(ckpt_dir, exist_ok=True)

    with pymupdf.open(pdf_path) as pdf:
        total_pages = len(pdf)

    batches = [
        (start, min(start + BATCH_SIZE - 1, total_pages))
        for start in range(1, total_pages + 1, BATCH_SIZE)
    ]
    print(f"Total pages: {total_pages} | Batches: {len(batches)} (size={BATCH_SIZE})")

    converter = None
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
            n_tables = sum(1 for c in batch_chunks if c["chunk_type"] == "table")
            all_chunks.extend(batch_chunks)

            dt_str = f"{dt:.1f}s" if dt is not None else "n/a"
            timing_rows.append({
                "batch": b_idx,
                "pages": f"{p_start}-{p_end}",
                "status": "resumed",
                "elapsed_sec": round(dt, 2) if dt is not None else "",
                "sec_per_page": round(dt / n_pages, 2) if dt is not None else "",
                "chunks": len(batch_chunks),
                "tables": n_tables,
            })
            print(
                f"  [Batch {b_idx}/{len(batches)}] Pages {p_start}-{p_end}: "
                f"RESUMED ({len(batch_chunks)} chunks, orig time: {dt_str})"
            )
            save_timing_log(timing_rows, timing_csv)
            continue

        if converter is None:
            print("  Initializing Docling DocumentConverter...")
            converter = DocumentConverter()

        t0 = time.time()
        print(f"  [Batch {b_idx}/{len(batches)}] Parsing pages {p_start}-{p_end}...", flush=True)
        result = converter.convert(pdf_path, page_range=(p_start, p_end))
        batch_chunks, current_section = extract_chunks_from_doc(
            result.document, doc_name, start_section=current_section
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
        n_tables = sum(1 for c in batch_chunks if c["chunk_type"] == "table")
        sec_per_page = dt / n_pages
        avg_t = sum(batch_times) / len(batch_times)
        remaining = len(batches) - b_idx
        eta_min = (avg_t * remaining) / 60.0

        timing_rows.append({
            "batch": b_idx,
            "pages": f"{p_start}-{p_end}",
            "status": "parsed",
            "elapsed_sec": round(dt, 2),
            "sec_per_page": round(sec_per_page, 2),
            "chunks": len(batch_chunks),
            "tables": n_tables,
        })
        save_timing_log(timing_rows, timing_csv)

        print(
            f"  [Batch {b_idx}/{len(batches)}] DONE in {dt:.1f}s ({sec_per_page:.1f}s/page) | "
            f"{len(batch_chunks)} chunks ({n_tables} tables) | "
            f"ETA: ~{eta_min:.1f} min",
            flush=True,
        )

    for idx, c in enumerate(all_chunks):
        prefix = "tbl" if c["chunk_type"] == "table" else "txt"
        c["chunk_id"] = f"{doc_name}_{prefix}_{idx}"

    # Print final per-batch timing summary
    print("\n--- Per-Batch Timing Summary ---")
    print(f"{'Batch':>5} | {'Pages':<7} | {'Status':<7} | {'Time(s)':>7} | {'s/Page':>6} | {'Chunks':>6} | {'Tables':>6}")
    print("-" * 62)
    total_sec = 0.0
    for r in timing_rows:
        t_val = r["elapsed_sec"] if r["elapsed_sec"] != "" else 0.0
        total_sec += float(t_val)
        print(
            f"{r['batch']:>5} | {r['pages']:<7} | {r['status']:<7} | "
            f"{str(r['elapsed_sec']):>7} | {str(r['sec_per_page']):>6} | "
            f"{r['chunks']:>6} | {r['tables']:>6}"
        )
    print("-" * 62)
    print(f"Total recorded parsing time: {total_sec:.1f}s ({total_sec/60:.1f} min) | Log saved -> {timing_csv}\n")

    return all_chunks


def main():
    doc_name = os.path.splitext(TARGET_PDF)[0]
    pdf_path = os.path.join(PDF_DIR, TARGET_PDF)
    cache_path = os.path.join(CACHE_DIR, f"{doc_name}_full_docling.json")

    if os.path.exists(cache_path):
        print(f"1. Loaded existing full Docling cache: {cache_path}")
        with open(cache_path, "r", encoding="utf-8") as f:
            chunks = json.load(f)
    else:
        print(f"1. Parsing FULL {TARGET_PDF} with Docling + Checkpoints (batch_size={BATCH_SIZE})...")
        t_start = time.time()
        chunks = parse_with_checkpoints(pdf_path, doc_name)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, indent=2, ensure_ascii=False)
        n_tables = sum(1 for c in chunks if c["chunk_type"] == "table")
        print(
            f"   Merged & saved {len(chunks)} chunks ({n_tables} tables) "
            f"in {(time.time() - t_start)/60:.1f} min -> {cache_path}"
        )

    print(f"2. Encoding {len(chunks)} chunks and persisting to ChromaDB ({CHROMA_DIR})...")
    t0 = time.time()
    embedder = SentenceTransformer(EMBED_MODEL_NAME)
    texts = [c["text"] for c in chunks]
    ids = [c["chunk_id"] for c in chunks]
    metadatas = [
        {
            "doc_name": c["doc_name"],
            "chunk_type": c["chunk_type"],
            "page_no": int(c["page_no"]) if c["page_no"] is not None else -1,
            "section_header": str(c["section_header"] or ""),
        }
        for c in chunks
    ]
    embs = embedder.encode(
        texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True
    ).tolist()

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    col = client.get_or_create_collection(name=COLLECTION_NAME)
    col.upsert(ids=ids, documents=texts, embeddings=embs, metadatas=metadatas)

    print(f"   Persisted {col.count()} total vectors in '{COLLECTION_NAME}' ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()