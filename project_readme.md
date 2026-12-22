# Layout-Aware & Schema-Grounded RAG with Calibrated Abstention

**Student:** T Swapna (BITS ID: `2024AC05359`)  
**Course:** AIMLCZG628T — S1-26_DISSERTATION-NSP2 (M.Tech AI & ML, BITS Pilani WILP)  
**Primary Objective:** Build an offline, zero-egress financial QA system over complex SEC 10-K/10-Q PDFs using Docling visual layout parsing, Hybrid Retrieval (`ChromaDB + BM25 + Weighted RRF k=60 + Cross-Encoder ablation`), local 4-bit quantized `qwen2.5:3b` via Ollama, and a calibrated abstention gate with 2D bounding-box provenance.

---

## Project Status Snapshot

| Phase | Outline Timeline | Status | Highlights |
| :--- | :--- | :--- | :--- |
| **Phase 1: Problem Formulation & Dataset Transition** | 31 Oct – 07 Nov 2026 | Completed | Outline (`2024AC05359.pdf`) submitted; shifted primary corpus from TAT-QA to native FinanceBench SEC PDFs |
| **Phase 2: Ingestion & Layout Parsing** | 08 Nov – 25 Nov 2026 | Completed | All 5 filings (818 pages) parsed with Docling, cached as JSON with 2D BBoxes & timing CSVs |
| **Phase 3: Hybrid Retrieval & Re-Ranking** | 25 Nov – 17 Dec 2026 | Completed | Persistent ChromaDB (`5,719` vectors), BM25, Weighted RRF (`75/25`), and Cross-Encoder ablation |
| **Phase 4: SLM Generation & Calibrated Abstention** | 06 Jan – 20 Jan 2027 | Completed (Core) | `qwen2.5:3b` JSON extraction, Row-Grounding Gate, self-healing fallback, 0 leaked hallucinations |
| **Phase 5: Router, RAGAS & Verification UI** | 21 Jan – 30 Jan 2027 | Planned | 3-way query router, multi-table ratio computation, RAGAS evaluation, Streamlit BBox viewer |

---

## Repository Structure

```text
RAG/
├── README.md                          # Build log, architecture notes, and experiment results
├── requirements.txt                   # Python dependencies
├── data/
│   ├── raw_pdfs/                      # 5 native SEC 10-K/10-Q PDFs (818 pages)
│   ├── financebench_qa.json           # Ground-truth QAs & evidence metadata (150 total; 11 matched)
│   ├── parsed_cache/                  # Full Docling JSON caches, 5-page checkpoints & timing CSVs
│   ├── chroma_db/                     # Persistent ChromaDB vector store (5,719 vectors)
│   ├── results_all_11.csv             # Multi-filing benchmark log (08_benchmark_all_11.py)
│   └── results_08b_reranker.csv       # Cross-encoder ablation log (08b_reranker_ablation.py)
├── archive_tatqa/                     # Legacy TAT-QA exploration scripts (reference only)
│   ├── download_tat_qa.py
│   ├── convert_tatqa_to_pdf-tat.py
│   └── test_docling-tat - Copy.py
├── download_financebench.py           # Corpus & QA download script
├── test_financebench_docling.py       # Single-page oracle pilot (3M 2018 10-K, p60)
├── 01_audit_financebench.py           # Corpus & PDF page audit
├── 02_parse_compare.py                # Naive PyMuPDF vs. Docling parsing (p55–65)
├── 03_retrieval_ablation.py           # Retrieval ablation v1 (Dense, BM25, RRF, CE)
├── 03b_retrieval_fixed.py             # Retrieval fix v2 (stopword cleaning + RRF 75/25)
├── 04_generation_benchmark.py         # Prompting benchmark (Naive vs. Schema-Grounded)
├── 04b_generation_fix.py              # Single-table JSON extraction + Row-Grounding Gate
├── 05_abstention_gate.py              # Self-healing fallback + unanswerable abstention (n=4)
├── 06_build_full_index.py             # Checkpointed full parse & ChromaDB index (3M 2018 10-K)
├── 06b_index_remaining_pdfs.py        # Checkpointed indexing of remaining 4 filings
├── 07_full_corpus_eval.py             # Full 160-page stress test (1,118 vectors)
├── 07b_table_filtered_eval.py         # Table-only filter + financial acronym expansion
├── 08_benchmark_all_11.py             # Multi-filing benchmark (5,719 vectors, n=11 QAs)
├── 08b_reranker_ablation.py           # RRF vs. RRF + Cross-Encoder ablation (n=11 QAs)
├── chroma_gui.py                      # Local Streamlit inspector for ChromaDB
├── 09_router_pipeline.py              # (Planned) 3-way query router + multi-table ratio math
├── 10_ragas_eval.py                   # (Planned) Local RAGAS evaluation
└── app.py                             # (Planned) Streamlit verification UI with BBox overlay
```

---

## Corpus & Persistent Index (`data/chroma_db`)

Collection: **`financebench_docling`** | Embedding Model: **`BAAI/bge-small-en-v1.5`** (384 dims) | Total: **`5,719` vectors across 818 pages**

| Filing | Pages | Chunks | Tables | Parsing Time | Upsert Time | Matched QAs (Gold Pages) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `3M_2018_10K.pdf` | 160 | 1,118 | 117 | 11.1 min *(b3–b32)* | 51.0s | 2 (`[60]`, `[58]`) |
| `3M_2023Q2_10Q.pdf` | 92 | 635 | 76 | *(cached)* | 34.6s | 3 (`[5]`, `[1]`, `[62]`) |
| `ADOBE_2015_10K.pdf` | 116 | 875 | 92 | 6.4 min (`385.4s`) | 49.9s | 1 (`[59, 63]`) |
| `ACTIVISIONBLIZZARD_2019_10K.pdf` | 198 | 1,298 | 99 | 8.7 min (`524.8s`) | 80.6s | 2 (`[69, 70]`, `[70, 73]`) |
| `3M_2022_10K.pdf` | 252 | 1,793 | 113 | 18.4 min (`1,101.6s`) | 115.0s | 3 (`[48, 50, 52]`, `[27]`, `[25]`) |

### Observed Parsing Anomalies
* **Table-density runtime split (`3M_2018_10K`):** Narrative-only batches ran at `0.93–1.06s/page` vs. table-heavy batches at `10.76–13.03s/page`.
* **Latency spike (`3M_2022_10K`, Batch 5, p21–25):** Took `552.4s` (`110.5s/page`, 5 tables) — roughly half of that PDF's total parse time.
* **Docling cell-drop warnings (`MatchingPostProcessor`):**
  * `3M_2018_10K` b18 (p86–90): dropped `1 of 22` cells (`2x7` grid)
  * `ACTIVISIONBLIZZARD_2019_10K` b27 (p131–135): dropped `6 of 19` cells (`4x2` grid)
  * `3M_2022_10K` b27 (p131–135): dropped `4 of 21` cells (`2x2` grid)
* **OCR warnings (`RapidOCR`):** Empty text detection on `ACTIVISIONBLIZZARD_2019_10K` b27 and b33.

---

## Experiment Summary Table

| Stage | Script / Scope | Metric(s) | Key Result |
| :--- | :--- | :--- | :--- |
| **Pilot** | `test_financebench_docling.py` (3M 2018 p60, Oracle) | Exact Extraction | `(USD 1,577)` million vs. Gold `$1577.00`; exact 2D BBox preserved |
| **Exp 1** | `02_parse_compare.py` (3M 2018 p55–65) | BBox / Schema / Time | Naive PyMuPDF: `0%` BBox, `0.07s` \| Docling: `100%` BBox + header, 6 tables, `88.65s` |
| **Exp 2a** | `03_retrieval_ablation.py` (v1, p55–65, n=2) | MRR | Docling Dense: `0.75` \| RRF: `0.27` \| CE: `0.14` \| BM25: `0.08` |
| **Exp 2b** | `03b_retrieval_fixed.py` (v2, p55–65, n=2) | MRR | BM25 Clean: `0.58` \| RRF `50/50`: `0.60` \| RRF `75/25`: **`0.75`** (`R@3=1.00`) |
| **Exp 3a** | `04_generation_benchmark.py` (p55–65, n=2) | Grounding & Errors | Multi-table context caused wrong-row extractions (`$8,738M`, `$3,193M`) |
| **Exp 3b** | `04b_generation_fix.py` + `05_abstention_gate.py` (n=4) | Answer / Refusal Acc. | **2/2** Answerable exact, **1** hallucination blocked, **2/2** Unanswerable abstained |
| **Exp 4a** | `07_full_corpus_eval.py` (Full 160 pp, 1,118 vec) | End-to-End (n=4) | `03029` PASS; `04672` safely abstained (narrative crowding + `ppne` mismatch) |
| **Exp 4b** | `07b_table_filtered_eval.py` (117 tables + expansion) | End-to-End (n=4) | **4/4** (`03029` `#1`, `04672` `#3` recovered, `p59` hallucination blocked, 2/2 abstained) |
| **Exp 5** | `08_benchmark_all_11.py` (All 5 PDFs, n=11) | R@1 / R@3 / R@5 / MRR | `36.4%` / `63.6%` / `63.6%` / **`0.497`** \| `2/11` exact, `9/11` abstained, `0` leaked |
| **Exp 6** | `08b_reranker_ablation.py` (Top-15 CE rerank, n=11) | R@1 / R@3 / R@5 / MRR | `9.1%` / `36.4%` / `54.5%` / **`0.279`** (rejected generic MS MARCO reranker) |

---

## Detailed Experiment Log

### Phase 1: Problem Formulation & Dataset Transition
* Submitted Dissertation Outline (`2024AC05359.pdf`) and completed Outline Viva (approved by Prof. Dhruba Adhikary).
* **Dataset Shift:** Transitioned primary benchmark from **TAT-QA** (pre-parsed JSON/HTML snippets) to **FinanceBench** (native 92–252 page SEC 10-K/10-Q PDFs) to stress-test visual layout parsing and full-document retrieval. Legacy TAT-QA scripts are archived in `archive_tatqa/`.
* **Examiner Mandates:** Prevent numeric hallucinations across parsing and generation; benchmark offline quantized weights (`qwen2.5:3b`); log all parsing, retrieval, and prompting ablations systematically.

### Phase 2: Parsing, Retrieval & Verification Iterations
* **`01_audit_financebench.py`:** Audited `data/financebench_qa.json` (`150` total entries) and the 5 downloaded PDFs (`818` pages, `11` matched QAs).
* **`02_parse_compare.py` (Pages 55–65, `3M_2018_10K`):**
  * **Naive PyMuPDF:** 30 flat chunks in `0.07s` — Page 60 `(1,577)` lost header and coordinates (`Has BBox: False`).
  * **Docling Layout:** 55 chunks (`6` tables) in `88.65s` — preserved full Cash Flow header, table Markdown, and exact 2D BBox (`l=55.53, t=703.72, r=544.61, b=296.59, BOTTOMLEFT`).
* **`03_retrieval_ablation.py` & `03b_retrieval_fixed.py` (Pages 55–65, n=2):**
  * Raw BM25 scored `0.08 MRR` due to conversational stopwords matching narrative pages. Stripping boilerplate lifted BM25 to `0.58`, RRF `50/50` to `0.60`, and **Weighted RRF `75/25`** to **`0.75 MRR`** (`R@1=0.50, R@3=1.00, R@5=1.00`).
* **`04_generation_benchmark.py` → `04b_generation_fix.py` → `05_abstention_gate.py`:**
  * Passing multiple tables together led `qwen2.5:3b` to pull wrong rows (`$8,738M`, `$3,193M`).
  * Switching to **single-table structured JSON extraction + deterministic Row-Grounding Gate + unit normalization + fallback to next candidate** produced **2/2 exact answerable** (`$1,577.00`, `$8.738B`), **1 hallucination blocked** (`6.866` on p59), and **2/2 unanswerable abstained**.

### Phase 3: Full-Corpus Scaling & Cross-Encoder Ablation
* **`06_build_full_index.py` & `06b_index_remaining_pdfs.py`:** Checkpointed 5-page-batch Docling pipeline across all 5 filings, persisting **`5,719` vectors** in `data/chroma_db`.
* **`07_full_corpus_eval.py` vs. `07b_table_filtered_eval.py` (`3M_2018_10K`, 1,118 vectors):**
  * Unfiltered full-PDF retrieval flooded Dense Top-5 with narrative chunks around p100, causing `04672` (p58) to miss.
  * Filtering ChromaDB + BM25 to `chunk_type="table"` (117 tables) and expanding `ppne`/`capex`/`capital expenditure` moved p60 from `#3 → #1`, recovered p58 at `#3`, and achieved **4/4 end-to-end** with 0 hallucinations leaked.
* **`08_benchmark_all_11.py` (All 5 filings, `5,719` vectors, n=11 matched QAs):**
  * **Answered:** `2/11` exact (`03029`, `04672`) | **Abstained:** `9/11` | **Hallucinations Blocked:** `1` (`6.866` on p59) | **Leaked:** `0`.
  * **Root-cause breakdown:**
    * *Single-metric lookups (`2/11`):* `2/2` retrieved Top-3 and answered accurately.
    * *Multi-table ratios (`4/11`):* `4/4` retrieved Top-2 (`02987` #1, `07966` #1, `04735` #2, `00499` #1), but single-table extraction cannot compute cross-table ratios.
    * *Qualitative / hybrid / cover-page (`5/11`):* Table-only filter excluded required narrative/header context (`01226`, `00941`, `01858`, `01865`).
* **`08b_reranker_ablation.py` (Top-15 Cross-Encoder Re-Ranking, n=11):**

| Metric | Weighted RRF (`75/25`) | RRF + Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) | Delta |
| :--- | :---: | :---: | :---: |
| **Recall@1** | **4/11 (36.4%)** | 1/11 (9.1%) | −27.3 pp |
| **Recall@3** | **7/11 (63.6%)** | 4/11 (36.4%) | −27.2 pp |
| **Recall@5** | **7/11 (63.6%)** | 6/11 (54.5%) | −9.1 pp |
| **MRR** | **0.497** | 0.279 | −0.218 |

  * **Head-to-head:** `1` improved (`01865`: `8 → 7`), `3` tied, `7` regressed | Added latency: mean **`0.832s/query`** (`min 0.784s`, `max 1.162s`, `total 9.153s`).
  * **Decision:** Retained **`Weighted RRF (75/25)`** as the active retriever; the generic MS MARCO cross-encoder degraded table ranking due to prose-vs-Markdown domain mismatch and 512-token truncation.

---

## Quick Inspection Commands

```powershell
# Inspect stored ChromaDB chunks, metadata, and 384-dim embeddings in browser
streamlit run chroma_gui.py

# Re-run multi-filing benchmark or cross-encoder ablation (uses persistent ChromaDB)
python 08_benchmark_all_11.py
python 08b_reranker_ablation.py
```

---

## Upcoming Post-Mid-Sem Work
1. **`09_router_pipeline.py`:** Deduplicate candidates by `page_no` and add a 3-way query router (`Lookup`, `Multi-table Ratio` with Python arithmetic, `Narrative/Hybrid`).
2. **Re-benchmark & Ablation:** Compare `08` (single-table) vs. `09` (routed) across all 11 matched QAs plus unanswerable controls.
3. **`10_ragas_eval.py`:** Compute local RAGAS metrics (`faithfulness`, `answer relevancy`) if required by rubric.
4. **`app.py`:** Build interactive Streamlit verification dashboard rendering the cited PDF page with PyMuPDF and highlighting the exact Docling 2D bounding box.