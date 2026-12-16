# Sprint log

## Sprint 4

Goal: ingest the corpus, then retrieval and generation with citations (Phases 1–3).

### Phase 1: Ingestion (2026-12-17)

| Task | DONE WHEN | Evidence |
|---|---|---|
| P1-1 Loader | Page count and first 300 chars of page 1 match the PDF | `python -m rag.loader "data/raw/Lecture 8 Metastability-v4.pdf"` → 39 of 39 pages; page 1 reads "Digital Systems Design / Asynchronous inputs, Metastability and Synchronisers", matching the title slide. Across all 12 decks, 433 of 588 slides have ≥ 50 characters of text. |
| P1-2 Chunker | `pytest tests/test_chunker.py -q` passes | 6 passed |
| P1-3 Schema | `\d chunks` shows the vector column, `\di` shows the HNSW index | `embedding vector(768)`, `chunks_embedding_hnsw` (768 because of the local embedding model, see `docs/decisions.md`) |
| P1-4 Embedder | Embedding "test" returns the full vector | 768 floats; 150 texts embedded across two batches |
| P1-5 Ingest | First run `documents=N chunks=M` with M ≥ 300; second run skips everything | First: `documents=12 chunks=433 skipped=0` (80 s on CPU). Second: `documents=0 chunks=0 skipped=12` |

Notes:
- One chunk per slide: no slide reaches 500 tokens (max 318, mean 100), so the overlap never triggers on this corpus.
- Sample search "What causes metastability…" returns Lecture 8 pages 15, 16, 18 (similarity 0.77–0.80). Similarities run high with nomic-embed-text, so `MIN_SIMILARITY = 0.30` will probably not reject anything; tune it in P2-2.
