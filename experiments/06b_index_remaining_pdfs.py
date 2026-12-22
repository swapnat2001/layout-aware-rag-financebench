import csv
import json
import os
import sys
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

# Ordered smallest -> largest
TARGET_PDFS = [
    "3M_2023Q2_10Q.pdf",
    "ADOBE_2015_10K.pdf",
    "ACTIVISIONBLIZZARD_2019_10K.pdf",
    "3M_2022_10K.pdf",
]

BATCH_SIZE = 5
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


def parse_with_checkpoints(pdf_path, doc_name, converter):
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
                f"RESUMED ({len(batch_chunks)} chunks)"
            )
            save_timing_log(timing_rows, timing_csv)
            continue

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
            f"{len(batch_chunks)} chunks ({n_tables} tables) | ETA: ~{eta_min:.1f} min",
            flush=True,
        )

    for idx, c in enumerate(all_chunks):
        prefix = "tbl" if c["chunk_type"] == "table" else "txt"
        c["chunk_id"] = f"{doc_name}_{prefix}_{idx}"

    total_sec = sum(float(r["elapsed_sec"]) for r in timing_rows if r["elapsed_sec"] != "")
    print(f"  Finished {doc_name} parsing: {total_sec:.1f}s ({total_sec/60:.1f} min) | Timing CSV -> {timing_csv}")
    return all_chunks


def upsert_to_chroma(chunks, doc_name, embedder, col):
    t0 = time.time()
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

    # Upsert in safe chunks of 500 to avoid SQLite batch-size limits
    for i in range(0, len(ids), 500):
        col.upsert(
            ids=ids[i : i + 500],
            documents=texts[i : i + 500],
            embeddings=embs[i : i + 500],
            metadatas=metadatas[i : i + 500],
        )

    print(
        f"  Upserted {len(ids)} vectors for {doc_name} in {time.time() - t0:.1f}s | "
        f"Collection total: {col.count()}"
    )


def main():
    # Optional CLI arg: run just one PDF (e.g. python 06b_index_remaining_pdfs.py 3M_2023Q2_10Q.pdf)
    selected = sys.argv[1:] if len(sys.argv) > 1 else TARGET_PDFS

    print("Initializing shared Docling converter, embedder, and Persistent ChromaDB...")
    converter = None
    embedder = SentenceTransformer(EMBED_MODEL_NAME)
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    col = client.get_or_create_collection(name=COLLECTION_NAME)
    print(f"Existing vectors in '{COLLECTION_NAME}': {col.count()}\n")

    for pdf_file in selected:
        doc_name = os.path.splitext(pdf_file)[0]
        pdf_path = os.path.join(PDF_DIR, pdf_file)
        cache_path = os.path.join(CACHE_DIR, f"{doc_name}_full_docling.json")

        if not os.path.exists(pdf_path):
            print(f"[SKIP] File not found: {pdf_path}")
            continue

        print("=" * 75)
        print(f"PROCESSING: {pdf_file}")
        if os.path.exists(cache_path):
            print(f"  Loaded existing cache: {cache_path}")
            with open(cache_path, "r", encoding="utf-8") as f:
                chunks = json.load(f)
        else:
            if converter is None:
                converter = DocumentConverter()
            chunks = parse_with_checkpoints(pdf_path, doc_name, converter)
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(chunks, f, indent=2, ensure_ascii=False)
            n_tables = sum(1 for c in chunks if c["chunk_type"] == "table")
            print(f"  Saved {len(chunks)} chunks ({n_tables} tables) -> {cache_path}")

        upsert_to_chroma(chunks, doc_name, embedder, col)

    print("\nALL DONE!")
    print(f"Final vector count in '{COLLECTION_NAME}': {col.count()}")


if __name__ == "__main__":
    main()