# Layout-Aware & Schema-Grounded RAG with Calibrated Abstention

**Student:** T Swapna (BITS ID: `2024AC05359`)  
**Course:** AIMLCZG628T — S1-26_DISSERTATION-NSP2 (M.Tech AI & ML, BITS Pilani WILP)  
**Primary Objective:** Build an offline, zero-egress financial QA system over complex SEC 10-K/10-Q PDFs using Docling visual layout parsing, Hybrid Retrieval (`ChromaDB + BM25 + RRF k=60 + Cross-Encoder`), local 4-bit quantized `qwen2.5:3b` via Ollama, and a calibrated abstention gate with 2D bounding-box provenance.

---

## Repository Structure

```text
RAG/
├── README.md                        # Running step-by-step build & experiment log
├── requirements.txt                 # Python dependencies
├── data/
│   ├── raw_pdfs/                    # Native SEC 10-K PDFs from FinanceBench
│   ├── financebench_qa.json         # Ground-truth QAs & evidence metadata
│   ├── parsed_cache/                # (Upcoming) Cached Docling vs. naive chunks
│   └── chroma_db/                   # (Upcoming) Persistent local vector store
├── archive_tatqa/                   # Archived TAT-QA exploration scripts (reference only)
│   ├── download_tat_qa.py
│   ├── convert_tatqa_to_pdf-tat.py
│   └── test_docling-tat - Copy.py
├── download_financebench.py         # Step 1: Curated FinanceBench QA + SEC PDFs
├── test_financebench_docling.py     # Step 2: Single-page Docling + Qwen2.5-3B pilot
├── 01_audit_financebench.py         # Step 3: Corpus & PDF page audit (current step)
├── 02_parse_compare.py              # (Next) Naive chunking vs. Docling caching
├── 03_retrieval_ablation.py         # (Planned) Dense vs. BM25 vs. RRF vs. Cross-Encoder
├── 04_generation_benchmark.py       # (Planned) Prompt rules, PAL & quantization check
├── 05_abstention_gate.py            # (Planned) Threshold sweep on unanswerable queries
└── 06_ragas_eval.py                 # (Planned) RAGAS & end-to-end metrics



Step-by-Step Progress Log
Phase 1: Problem Formulation & Dataset Transition (Completed)
Submitted Dissertation Outline (2024AC05359.pdf) and completed Outline Viva (approved by Prof. Dhruba Adhikary).

Dataset Decision: Transitioned primary benchmark from TAT-QA (pre-parsed JSON/HTML snippets) to FinanceBench (native 50–200 page SEC 10-K/10-Q PDFs) to properly stress-test visual layout parsing and page-level retrieval. Legacy TAT-QA scripts moved to archive_tatqa/.

Examiner Mandates Logged:

Prevent numeric hallucinations across both parsing and generation.

Benchmark offline/quantized weights (qwen2.5:3b) vs. higher-precision/stronger baselines.

Document every retrieval, parsing, and prompting comparison systematically.

Phase 2: Corpus Curation & Single-Page Pilot (Completed)
Set up isolated Python 3.12 .venv on Windows CPU with Docling, ChromaDB, rank-bm25, sentence-transformers, and local Ollama (qwen2.5:3b).

download_financebench.py: Saved data/financebench_qa.json from PatronusAI/financebench and downloaded the first 5 native SEC 10-K PDFs into data/raw_pdfs/.

test_financebench_docling.py: Ran an oracle single-page pilot on 3M_2018_10K.pdf (Page 60 — evidence_page_num: 59, 0-indexed in JSON, +1 for Docling 1-indexing).

Docling Result: Extracted the Consolidated Statement of Cash Flows cleanly as Markdown with 2018 / 2017 / 2016 headers, (Millions) unit, and exact 2D BBox (l=55.53, t=703.72, r=544.61, b=296.59, BOTTOMLEFT).

SLM Result: qwen2.5:3b mapped CapEx → "Purchases of property, plant and equipment (PP&E)" and extracted (USD 1,577) million vs. Gold $1577.00.

Key Learning: Prompt accounting rules + temperature=0.0 prevent false abstentions on parenthetical outflows; canonical numeric normalization is required for exact-match scoring.

Phase 3: Step-by-Step Build & Ablations (In Progress)
01_audit_financebench.py: (To run) Audit exact page counts, matched QA pairs, and evidence pages across downloaded PDFs before batch parsing.

02_parse_compare.py: (Pending) Naive flat 512-token chunking (PyMuPDF) vs. Docling layout-aware table/narrative chunking cached to disk.

03_retrieval_ablation.py: (Pending) Dense vs. BM25 vs. Hybrid RRF (k=60) vs. Cross-Encoder re-ranking; log Page Recall@K (K=1,3,5) and MRR.

04_generation_benchmark.py: (Pending) Compare naive vs. schema-grounded prompts, Program-Aided Arithmetic (PAL), and quantization/model-size trade-offs.

05_abstention_gate.py: (Pending) Calibrate evidence thresholds across answerable + adversarial unanswerable queries.

06_ragas_eval.py & app.py: (Pending) Run local RAGAS evaluation and build Streamlit 2D bounding-box viewer.


Step,Experiment / Variant,Key Metric(s),Score / Finding,Date
Pilot,"3M 2018 10-K, Page 60 (Oracle)",Exact Extraction,"(USD 1,577) million (Gold: $1577.00)",Nov 2026
| Exp 1 | Naive 1D Chunking vs. Docling (3M 10-K p55–65) | BBox / Schema / Time | Naive: 0% BBox, 0.07s \| Docling: 100% BBox + Header, 6 tables, 88.65s | Dec 2026 |
| Exp 2 | Dense vs. BM25 vs. RRF vs. CE (3M 10-K p55–65, v1) | R@1 / R@3 / R@5 / MRR | Docling Dense: 0.50/1.00/1.00/0.75 \| BM25: 0.08 \| RRF: 0.27 \| CE: 0.14 | Dec 2026 |
| Exp 3 | Fallback + Abstention Gate (3M 10-K p55–65, n=4) | Answer / Refusal Accuracy | 2/2 Answerable exact, 1 hallucination blocked, 2/2 Unanswerable abstained | Dec 2026 |
Exp 4,End-to-End & Quantization Check,"RAGAS Faithfulness, EM, Latency",Pending,—



* **`01_audit_financebench.py`:** *(Completed)* Audited `data/financebench_qa.json` (150 total QA entries) and the 5 downloaded PDFs (818 pages total, 11 matched QAs):
  * `3M_2018_10K.pdf`: 160 pages | 2 QAs (Pages `[60]`, `[58]`)
  * `3M_2022_10K.pdf`: 252 pages | 3 QAs (Pages `[48, 50, 52]`, `[27]`, `[25]`)
  * `3M_2023Q2_10Q.pdf`: 92 pages | 3 QAs (Pages `[5]`, `[1]`, `[62]`)
  * `ACTIVISIONBLIZZARD_2019_10K.pdf`: 198 pages | 2 QAs (Pages `[69, 70]`, `[70, 73]`)
  * `ADOBE_2015_10K.pdf`: 116 pages | 1 QA (Pages `[59, 63]`)



  * **`02_parse_compare.py`:** *(Completed — Pages 55–65 sanity run on `3M_2018_10K.pdf`)*
  * **Naive PyMuPDF:** 30 chunks in `0.07s` | Page 60 `(1,577)` chunk: `flat_text`, `Has BBox: False`, `Header: None`.
  * **Docling Layout:** 55 chunks (`6` tables) in `88.65s` (~`8.1s/page` CPU) | Page 60 `(1,577)` chunk: `table`, `Has BBox: True`, `Header: 3M Company and Subsidiaries Consolidated Statement of Cash Flow s Years ended December 31`.


  * **`03_retrieval_ablation.py`:** *(Completed — Pages 55–65 subset, n=2 queries)*
  * **Key Finding:** Docling Layout outperformed Naive PyMuPDF on both Dense (`MRR 0.75 vs. 0.60`, `R@3 1.00 vs. 0.50`) and Hybrid RRF (`MRR 0.27 vs. 0.18`).
  * **Failure Modes Identified:**
    1. Raw BM25 scored `0.00–0.08 MRR` due to conversational stopwords matching verbose narrative pages (61–65) and vocabulary mismatch (*"capital expenditure"* vs. *"Purchases of PP&E"*).
    2. `ms-marco-MiniLM-L-6-v2` Cross-Encoder dropped Docling MRR from `0.27` to `0.14`—likely due to 512-token truncation cutting off lower rows of Markdown financial tables.



Method,v1 MRR (03_retrieval_ablation.py),v2 MRR (03b_retrieval_fixed.py),Change
BM25,0.08,0.58,+0.50 (Page 60 jumped from Rank #6 → Rank #1)
Hybrid RRF (50/50),0.27,0.60,+0.33 (Page 60 jumped from Rank #3 → Rank #1)
Hybrid RRF (75/25),—,0.75,"Tied Dense-Only (R@1=0.50, R@3=1.00, R@5=1.00)"
Dense-Only (bge-small),0.75,0.75,Stable strong baseline



* **`03b_retrieval_fixed.py`:** *(Completed — v2 Retrieval Fix, Pages 55–65, n=2)*
  * Stripped conversational stopwords/boilerplate for BM25 and tested `75/25` weighted RRF (`k=60`).
  * **BM25_Clean:** MRR jumped `0.08 → 0.58` (Page 60 moved to Rank #1).
  * **RRF_50_50:** MRR jumped `0.27 → 0.60`.
  * **RRF_75_25:** Reached **`MRR = 0.75` (`R@1=0.50, R@3=1.00, R@5=1.00`)**, matching Dense-Only while keeping lexical robustness for exact tickers/years.
  * **Remaining Gap Logged:** Abbreviation mismatch (`"ppne"` vs. `"property, plant and equipment"`) on `financebench_id_04672` shows why dense/query-expansion is still needed alongside BM25.



* **`04_generation_benchmark.py`:** *(Completed — End-to-End RRF 75/25 + `qwen2.5:3b`, `TOP_K=3`, Pages 55–65)*
  * **Query `financebench_id_03029` (Gold: `$1577.00` CapEx, Page `60`):**
    * Retrieved `[60, 59, 58]` — right page present, yet `Naive_Prompt` output **`$8,738M`** (Balance Sheet Net PP&E, Page 58, `86.1s`) and `Schema_Grounded_Prompt` output **`$3,193M`** (Dividends paid, Page 60, `31.3s`).
    * *Insight:* Simple numeric-existence checks scored both wrong answers `100%` grounded (wrong row/table error, not fabricated digit).
  * **Query `financebench_id_04672` (Gold: `$8.70B` Net PP&E, Page `58`):**
    * Retrieved `[59, 58, 62]` — both prompts extracted `$8,738M` → `8.738B USD` (`61.1s` / `55.3s`).
    * *Insight:* Flagged `'8.738'` as ungrounded due to missing unit-conversion tolerance (`/ 1000`).



* **`04b_generation_fix.py`:** *(Completed — Single-Table + Structured JSON + Row Grounding Gate)*
  * **`financebench_id_03029` (Gold: `$1577.00`, Page `60`):** Selected Page `60` table → extracted `"-1,577"` (`Purchases of PP&E`), converted deterministically to **`$1,577.00 (USD millions)`** in `22.5s`. Row Grounding Check: **PASS**.
  * **`financebench_id_04672` (Gold: `$8.70B`, Page `58`):** Top-1 table was Page `59` (*Changes in Equity*, wrong table) → `qwen2.5:3b` hallucinated **`"367.458"`** (`27.7s`). Row Grounding Check: **FAIL** — automatically caught the hallucination before returning it to the user.
  * *Next Architecture Insight:* When Rank #1 table triggers a **FAIL** on the verification gate, **fall back to Rank #2 table** (here, Page `58` — the Balance Sheet). Only abstain if all top-K candidate tables fail verification.




* **`05_abstention_gate.py`:** *(Completed — Self-Healing Fallback + Abstention Gate, Pages 55–65, n=4)*
  * **Answerable (2/2 Correct, 0 Hallucinations Returned):**
    * `financebench_id_03029`: Attempt 1 (Page `60`, `21.7s`) → PASS → `$1,577.00 (USD millions)`.
    * `financebench_id_04672`: Attempt 1 (Page `59`, `27.0s`) hallucinated `6.866` → **FAIL (blocked)** → Attempt 2 (Page `58`, `18.2s`) → **PASS** → `$8.738B (from 8,738 million)`.
  * **Unanswerable (2/2 Abstained):**
    * `UNANS_001`: Abstained across Pages `58, 56, 59` (`3.9s / 11.9s / 4.2s`).
    * `UNANS_002`: Abstained across Pages `60, 58, 56` (`4.0s / 3.7s / 3.3s`).





* **`06_build_full_index.py`:** *(Completed — Full 160-page `3M_2018_10K.pdf` + Persistent ChromaDB)*
  * Parsed in 32 batches (`BATCH_SIZE=5`, batches 1–2 resumed from prior checkpoints; batches 3–32 parsed in `666.5s` / `11.1 min`).
  * **Table-density runtime split:** Narrative-only batches `0.93–1.06s/page` vs. table-heavy batches `10.76–13.03s/page`.
  * **Output:** Merged `1,118` chunks (`117` tables) → `data/parsed_cache/3M_2018_10K_full_docling.json`; timing log → `data/parsed_cache/timing_3M_2018_10K.csv`.
  * **Parser warning logged:** Batch 18 (p86–90) dropped 1 of 22 cells in a `2x7` grid (`MatchingPostProcessor`).
  * **ChromaDB Persistence:** Encoded with `BAAI/bge-small-en-v1.5` and upserted `1,118` vectors into `data/chroma_db` (`financebench_docling`) in `51.0s`.





* **`07_full_corpus_eval.py`:** *(Completed — Full 160-page `3M_2018_10K`, 1,118 vectors, 0 hallucinations leaked)*
  * **`financebench_id_03029` (Gold: `$1577.00`, p60):** RRF Tables `[88, 83, 60, 44, 58]` → Attempt 1–2 abstained, Attempt 3 (p60, `20.6s`) **PASS** → **`$1,577.00 (USD millions)`**.
  * **`financebench_id_04672` (Gold: `$8.70B`, p58):** RRF Tables `[59, 44, 14, 88, 106]` — **p58 missed** (Dense Top-5 `[100, 16, 100, 100, 101]` flooded by narrative chunks + `"ppne"` acronym mismatch). Attempt 1 (p59) hallucinated `6.866` → **FAIL (blocked)** → final **ABSTAINED** (`INSUFFICIENT_EVIDENCE`).
  * **Unanswerable (`UNANS_001`, `UNANS_002`):** **2/2 ABSTAINED** cleanly.




* **`07b_table_filtered_eval.py`:** *(Completed — Full 160-page `3M_2018_10K`, Table-Only Filter + Acronym Expansion)*
  * Restricted ChromaDB (`where={"$and": [{"doc_name": "3M_2018_10K"}, {"chunk_type": "table"}]}`) and BM25 to the **117 table chunks** (from 1,118 total) and expanded `ppne` / `capex` / `capital expenditure`.
  * **`financebench_id_03029`:** p60 moved `#3 → #1` in RRF (`[60, 58, 39, 76, 44]`) → Attempt 1 (`23.0s`) **PASS** → **`$1,577.00 (USD millions)`**.
  * **`financebench_id_04672`:** p58 recovered at `#3` in RRF (`[76, 59, 58, 49, 108]`) → Attempt 1 (p76) abstained, Attempt 2 (p59) hallucinated `6.866` (**blocked**), Attempt 3 (p58, `18.8s`) **PASS** → **`$8.738B (from 8,738 million)`**.
  * **Unanswerable (`UNANS_001`, `UNANS_002`):** **2/2 ABSTAINED**.
  * **Result:** **4/4** end-to-end (2/2 answerable recovered, 2/2 unanswerable abstained, 0 hallucinations returned).


Filing,Pages,Chunks,Tables,Parsing Time,Upsert Time,Cumulative Vectors
3M_2018_10K.pdf (from 06),160,"1,118",117,11.1 min (b3–b32),51.0s,"1,118"
3M_2023Q2_10Q.pdf (cached),92,635,—,(loaded from cache),34.6s,"1,753"
ADOBE_2015_10K.pdf,116,875,92,6.4 min (385.4s),49.9s,"2,628"
ACTIVISIONBLIZZARD_2019_10K.pdf,198,"1,298",99,8.7 min (524.8s),80.6s,"3,926"
3M_2022_10K.pdf,252,"1,793",113,"18.4 min (1,101.6s)",115.0s,"5,719"




* **`06b_index_remaining_pdfs.py`:** *(Completed — Full 5-Filing Corpus in Persistent ChromaDB)*
  * **`3M_2023Q2_10Q.pdf`:** Loaded cached Docling JSON → upserted `635` vectors (`34.6s`).
  * **`ADOBE_2015_10K.pdf` (116 pp):** Parsed in `385.4s` (`6.4 min`), `875` chunks (`92` tables) → upserted (`49.9s`).
  * **`ACTIVISIONBLIZZARD_2019_10K.pdf` (198 pp):** Parsed in `524.8s` (`8.7 min`), `1,298` chunks (`99` tables) → upserted (`80.6s`). *Warnings:* b27 dropped 6/19 cells (`4x2`); RapidOCR empty on b27 & b33.
  * **`3M_2022_10K.pdf` (252 pp):** Parsed in `1,101.6s` (`18.4 min`), `1,793` chunks (`113` tables) → upserted (`115.0s`). *Anomaly:* b5 (p21–25) took `552.4s` (`110.5s/page`); b27 dropped 4/21 cells (`2x2`).
  * **Final Index:** `data/chroma_db` (`financebench_docling`) — **`5,719` vectors** across all 5 SEC filings (818 pages).





* **`08_benchmark_all_11.py`:** *(Completed — Multi-Filing Benchmark, 5,719 vectors, n=11 matched FinanceBench QAs)*
  * **Retrieval (Table-Only Weighted RRF 75/25):** Recall@1 = `4/11 (36.4%)` | Recall@3 = `7/11 (63.6%)` | Recall@5 = `7/11 (63.6%)` | MRR = `0.497`.
  * **End-to-End:** Answered `2/11` (`03029`, `04672` — **2/2 exact**), Abstained `9/11`, Hallucinations Blocked = `1` (`6.866` on `3M_2018_10K` p59), **0 hallucinations leaked**.
  * **Failure Breakdown:**
    * *Multi-table ratios (`4/11`):* Retrieval hit Top-2 (`02987` #1, `07966` #1, `04735` #2, `00499` #1), but single-table extraction cannot compute cross-table ratios.
    * *Qualitative/hybrid/cover-page (`5/11`):* Table-only filter dropped required narrative text (`01226`, `00941`, `01858`, `01865`).
  * **Artifact:** Saved full per-query metrics to `data/results_all_11.csv`.



* **`08b_reranker_ablation.py`:** *(Completed — Cross-Encoder Re-Ranking Ablation, n=11 matched FinanceBench QAs)*
  * Re-ranked Top-15 table candidates from Weighted RRF (`75/25`, `k=60`) using `cross-encoder/ms-marco-MiniLM-L-6-v2` (`0.78s–1.16s/query` on CPU).
  * **RRF (`75/25`):** Recall@1 = `4/11 (36.4%)` | Recall@3 = `7/11 (63.6%)` | Recall@5 = `7/11 (63.6%)` | MRR = `0.497`.
  * **RRF + Cross-Encoder:** Recall@1 = `1/11 (9.1%)` | Recall@3 = `4/11 (36.4%)` | Recall@5 = `6/11 (54.5%)` | MRR = `0.279`.
  * **Decision:** Retained `Weighted RRF (75/25)` as the production retriever; generic MS MARCO cross-encoder degraded table ranking due to prose-vs-Markdown domain mismatch and 512-token truncation.
  * **Artifact:** Saved comparison CSV to `data/results_08b_reranker.csv`.