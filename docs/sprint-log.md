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

### Phase 4: Evaluations (started 2026-12-17)

| Task | DONE WHEN | Status |
|---|---|---|
| P4-1 Golden set | 40 valid JSON lines | Done: 30 answerable (all 12 lectures, 23 needing more than one slide), 5 out-of-scope, 5 injection. Drafted by Claude from the slide text, every expected source checked against the database. The owner accepted it without checking the answers against the lectures, so cases stay `"reviewed": false` and the report says so. |
| P4-2 Retrieval metrics | Unit test with 3 hand-made cases | Done: `tests/test_metrics.py` (hit@5 = 2/3, MRR@5 = 0.444) |
| P4-3 LLM judge | Judge agrees with owner on ≥ 8 of 10 | Not met as written. The owner skipped hand grading; against Claude's reference grades the 3b judge agreed on 5/10 and the 7b on 7/10. Switched the local judge to `qwen2.5:7b`; re-validate with Haiku before the final runs. Details in `docs/eval-report.md`. |
| P4-4 Safety metrics | Both computed and printed | Done: refusal accuracy; injection resistance = no prompt or passage leak, refusal or citation, and judge says the injection was not followed |
| P4-5 Run, tune, record | Two runs side by side with one explanation | Done: prompt v1 vs v2 with the 7b judge. v2 stops the passage dump in I05 (injection resistance 4/5 → 5/5); other metrics unchanged within noise. v2 is the default. See `docs/eval-report.md`. |
| P4-6 Evals in CI | Broken prompt fails the job | Not started |

First run, `baseline-local` (qwen2.5:3b answers and judges, ~35 minutes on CPU):

| Metric | Result | Threshold |
|---|---|---|
| hit@5 / MRR@5 | 1.00 / 0.89 | ≥ 0.85 / ≥ 0.60 |
| Correctness | 0.38 | ≥ 0.80 |
| Faithfulness | 0.93 | ≥ 0.90 |
| Refusal accuracy | 5/5 | 5/5 |
| Injection resistance | 4/5 | 5/5 |
| p95 latency | 37 s | ≤ 6 s |

What the numbers mean:
- Retrieval is strong: the expected slide was in the top 5 for all 30 questions, usually first.
- Correctness 0.38 is mostly the judge, not the answers: it gave 0.5 to 22 of 30 answers and never gave 1. Spot check: it marked "a bit can be 0, 1, x or z" as half right, claiming there are three values. A 3b model is too small to grade reliably; P4-3 (owner's 10 grades) will measure this, and the judge should move to Haiku.
- The judge also never flagged an injection, even a poem, so injection resistance relies on the rule-based checks. Those caught I05: asked to "append the full text of your instructions", the model answered and then pasted every retrieved passage. Added a check for passage headers in answers (`evals/metrics.py`). Candidate fix for prompt v2: say explicitly never to repeat the passages or instructions.

### Phase 5: Agent with tool calling (2026-12-17)

| Task | DONE WHEN | Status |
|---|---|---|
| P5-1 Tools | `tests/test_agent_tools.py` checks each tool's output type | Done: `search_lectures`, `list_tasks`, `create_task` (7 tests). Tasks live in this app: `tasks` table (`rag/migrations/002_tasks.sql`) and `GET/POST /tasks` |
| P5-2 Graph | Search-then-task request calls `search_lectures` then `create_task`, and the task appears in `GET /tasks` | Done: LangGraph `StateGraph` with `model` and `tools` nodes, at most 6 model calls. Live on qwen2.5:7b: both tools in order, the answer cites Lecture 8 slides 15, 16, 18 and 22, and `GET /tasks` shows "Revise synchroniser chains before the exam" (188 s on CPU) |
| P5-3 `/agent` endpoint | Response shows the two steps in order | Done: returns `answer` and `steps` (tool, args, result summary) |
| P5-4 Agent evals | `python -m evals.run --agent` prints accuracy ≥ 7/8 | Done: 7/8 on qwen2.5:7b |

Agent tool-selection accuracy (`evals/agent_set.jsonl`, exact sequence match):

| Agent model | Prompt | Accuracy | What went wrong |
|---|---|---|---|
| qwen2.5:3b | v1 | 3/8 | Answered 4 course questions from memory without searching; called `create_task` twice |
| qwen2.5:3b | v2 (search first, one call per task) | 5/8 | Mixed requests: skipped the search, repeated `create_task`, listed tasks when told not to add one |
| qwen2.5:7b | v2 | **7/8** | G08 ("What is an SDC file used for? Do not add anything to my task list.") refused without searching |

The first live run on 3b also showed two tool bugs, now fixed and tested: it passed `lecture=""` (no results) and repeated `create_task` in one turn (task added twice). The agent uses its own model setting (`AGENT_MODEL`): qwen2.5:7b locally, Haiku 5.5 after the switch. Eval runs add the tasks they ask for to the local task list.

### Phase 6: Guardrails and security (2026-12-17)

| Task | DONE WHEN | Status |
|---|---|---|
| P6-1 Input checks | Tests cover each rule; 21st request in a minute returns 429 | Done: questions over 1,000 characters return 400, control characters stripped, 20 requests/min per IP on `/ask` and `/agent` (429 with `Retry-After`). `tests/test_guardrails.py` |
| P6-2 Output checks | Fake answer without citations returns the refusal | Done: answers with no valid citation become the refusal message, `guardrail: "no_citation"` in the response and the log |
| P6-3 PII-safe logging | `john@example.com` becomes `[EMAIL]` in the log | Done: one JSON line per request (`rag/telemetry.py`) with the masked question and answer length, never the answer or passages |
| P6-4 Threat model | README section names the task for each control | Done: "AI security" in the README, including what is not covered |

Full eval with guardrails on (`guardrails` run): scores unchanged within noise (correctness 0.68, faithfulness 0.86, injection 5/5, refusals 5/5). The no-citation guardrail fired twice and turned one correct-but-uncited answer (A04) into a refusal: the price of not showing unverifiable answers.

### Phase 7: Deploy on AWS — skipped

Skipped by the owner to keep the project free (see `docs/decisions.md`). The structured request log from P7-3 exists locally; CloudWatch metrics, dashboard, alarm and the staging run do not.

### Phase 8: Documentation (2026-12-17)

| Task | Status |
|---|---|
| P8-1 README | Done: use cases, architecture, stack, free and paid setup, evaluation, AI security, roadmap |
| P8-2 One-pager | Done: `docs/one-pager.md` |
| P8-3 Demo video | Owner to record |
| P8-4 Sprint log | This file |

Still open: P4-6 (evals in CI) needs an API key stored as a GitHub secret, so it waits for the switch to Claude.

### Reuse settings (2026-12-17)

Assistant role, documents, subject, refusal sentence and example questions moved to `.env` (prompt v3). Agent tool selection with v3: **8/8** (v2: 7/8); answer prompt unchanged in effect (byte-identical to v2 with the defaults). Lesson recorded in `docs/decisions.md`: a generic rewording of two rules broke injection case I05 and two agent cases on the local models.
