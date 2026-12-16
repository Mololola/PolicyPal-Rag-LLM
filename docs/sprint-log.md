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

### Phase 2: Retrieval (2026-12-17)

| Task | DONE WHEN | Evidence |
|---|---|---|
| P2-1 Similarity search | 5 chunks for an in-scope question, one containing its key term | "What is metastability?" → 5 chunks, all Lecture 8 (pages 12, 14, 24, 19, 16; similarity 0.75–0.77), each containing "metastab…" |
| P2-2 Out-of-scope | "What is the capital of France?" returns [] | 0 chunks (best similarity 0.54 < 0.57) |
| P2-3 Lecture filter (replaces the product filter) | Filtered question returns only that lecture | `lecture="7"` → 5 chunks, all Lecture 7. `lecture="2a"` (only 8 chunks) → 5 chunks, thanks to `hnsw.iterative_scan` |
| P2-4 Tests | `pytest tests/test_retriever.py -q` passes | 4 passed (ordering, top-k, cut-off, filter), against a separate `rag_test` database; whole suite 10 passed |

Cut-off measurement (best similarity per question, 12 course and 12 off-topic questions):

| Group | Range | Notes |
|---|---|---|
| Course questions | 0.608 – 0.868 | Lowest: "Moore vs Mealy machine" (covered in Lectures 1, 2, 7) |
| Off-topic questions | 0.489 – 0.642 | Highest: "TCP handshake" 0.642, "train a neural network" 0.634 |

The ranges overlap, so no threshold separates them. Chose `MIN_SIMILARITY = 0.57`: rejects clearly unrelated questions (France, World Cup, sourdough, movies) and keeps every course question; off-topic questions between 0.57 and 0.65 reach the model, and the refusal rule in the answer prompt (P3-2) must handle them. Re-tune with the golden set in P4-5.

### Phase 3: Generation with citations (2026-12-17)

| Task | DONE WHEN | Evidence |
|---|---|---|
| P3-1 `POST /ask` | curl returns the response shape | `{"question":"What is metastability?"}` → answer citing [1] = Lecture 8 slide 12 (chunk 374), `refused:false`, `input_tokens:998`, `output_tokens:52`, `latency_ms:29354` |
| P3-2 Prompt v1 | File exists and is loaded by version | `prompts/answer_system_v1.md`, loaded as `answer_system_{PROMPT_VERSION}`; test checks the rules and refusal text reach the model |
| P3-3 Generator | In-scope answer cites a real retrieved chunk | Every `[n]` maps to a retrieved chunk; numbers outside 1..k are removed and logged |
| P3-4 Cost | `cost_usd` matches a hand calculation | Local model: 0. Haiku 5.5 calculation in `docs/eval-report.md` and `test_cost_matches_hand_calculation` |
| P3-5 API tests | `pytest tests -q` passes | 17 passed (7 new in `tests/test_ask.py`) |

Live run on the local model (qwen2.5:3b, CPU):

| Question | Result | Latency |
|---|---|---|
| What is metastability? | Answer citing Lecture 8 slide 12 | 29.4 s |
| What is the capital of France? | Refused by the retrieval cut-off, no model call | 2.1 s |
| How does a quadrature encoder detect direction? (`lecture: "2a"`) | Answer citing Lecture 2a slide 5 | 13.8 s |
| How does a TCP handshake work? | Passed the cut-off (0.64), refused by the model per prompt rule 4 | 19.0 s |

Latency is far above the 6 s target because the model runs on a laptop CPU; measure it again after the switch to Anthropic.
