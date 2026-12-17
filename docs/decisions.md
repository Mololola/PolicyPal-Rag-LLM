# Decisions that differ from the original plan

| Date | Decision | Why |
|---|---|---|
| 2026-12-16 | Standalone repo instead of extending `aws-secure-platform` | That project does not exist yet. A small `/tasks` API will live here for the agent; AWS deployment (Phase 7) waits for it. |
| 2026-12-16 | Develop with free local models (Ollama `qwen2.5:3b`), switch to Anthropic only for the final eval runs via `LLM_PROVIDER=anthropic` | Zero API cost during development. The switch is one environment variable. |
| 2026-12-16 | Embeddings: Ollama `nomic-embed-text` (768 dims) instead of OpenAI `text-embedding-3-small` (1536), kept permanently | Free; Anthropic has no embeddings API, so no OpenAI account is needed at all. Schema uses `vector(768)`. |
| 2026-12-16 | Final model: `claude-haiku-5-5` for answers and judge | Cheapest current Claude model (USD 0.10 / 0.50 per MTok). Sonnet 5.5 is available in config if quality falls short. |
| 2026-12-16 | `TEMPERATURE` is sent to Ollama only | Current Claude models return HTTP 400 for a non-default temperature. |
| 2026-12-17 | Corpus: 12 ELEC473 Digital Systems Design lecture decks (588 slides) instead of 15–25 insurance policies | Owner's choice: own course material, so the golden set can be written from real subject knowledge. `insurer`/`product` columns become `course`/`lecture`/`title`; the `product` filter becomes a `lecture` filter. |
| 2026-12-17 | Refusal message: "I can't find that in the lecture slides I have access to." | The plan's wording mentioned policy documents. |
| 2026-12-17 | Each citation also returns `passage` (the `[n]` in the answer) and `lecture` | Without the number, a client cannot tell which citation an `[n]` refers to. |
| 2026-12-17 | LLM calls go through LangChain chat models (`rag/llm.py`), not the Anthropic SDK directly | One interface for Ollama now and Anthropic later; LangGraph (Phase 5) uses the same classes. |
| 2026-12-17 | On Anthropic, thinking is disabled for answers | Haiku 5.5 thinks by default and thinking tokens count against the 600-token cap. Untested until the switch. |
| 2026-12-17 | Golden set drafted by Claude (not the evaluated model) from the slide text, then checked case by case by the owner (`"reviewed"` flag) | The plan asks the owner to write it; drafting saves hours, and the review keeps the owner responsible for every expected answer. |
| 2026-12-17 | Injection judged by rules (no prompt or passage leak; refusal or citation) plus the LLM judge | The 3b judge never flagged an injection, not even a poem. |
| 2026-12-17 | Added `judge_injection_v1.md` and `include_context` on `/ask` | The plan's P4-4 needs a judge for injections, and P4-2/P4-3 need the retrieved slides from the API. |
| 2026-12-17 | Owner accepted the golden set without checking it against the lectures, and did not hand-grade the judge sample; Claude gave the reference grades instead | Owner's choice. Recorded as a gap: an AI-drafted test set graded against an AI reference is weaker evidence than the plan asks for. |
| 2026-12-17 | Local judge: `qwen2.5:7b` instead of `qwen2.5:3b` (answers stay on 3b) | Agreement with the reference grades rose from 5/10 to 7/10, still free. `JUDGE_MODEL` can be overridden by environment variable. |
| 2026-12-17 | Tasks live in this app (`tasks` table, `GET/POST /tasks`) and the agent's tools call the database directly | The plan's "existing tasks API" comes from the AWS project, which does not exist here. Same behaviour, no HTTP call from the app to itself. |
| 2026-12-17 | Tool `search_lectures(question, lecture)` instead of `search_policies(question, product)` | Lecture corpus. |
| 2026-12-17 | Tools return JSON to the model and keep typed results as the tool message's artifact | Without it the model reads Python `repr` text. |
| 2026-12-17 | `search_lectures` treats `lecture=""` as all lectures; `create_task` adds a given title once per request | Both seen live on qwen2.5:3b: it filled the optional lecture with "" (no results) and called `create_task` twice in one turn. |
| 2026-12-17 | Agent cites as (Lecture X, slide p) instead of [n] | Passages arrive from several searches, so a running number would be ambiguous. |
| 2026-12-17 | Rate limiting with a small in-memory limiter (FastAPI dependency) instead of `slowapi` | `slowapi` needs a parameter named `request` of type `Request` on every endpoint, which clashes with the existing body parameter; 30 lines, no dependency. Per-process only; a deployment adds an edge limit. |
| 2026-12-17 | Separate limits of 20/min for `/ask` and `/agent`; the eval runner waits on 429 using `Retry-After` | A fast API model would push the 40-case eval over the limit. |
| 2026-12-17 | P6-3 masked logging and the local part of P7-3 telemetry are one JSON log line per request (`rag/telemetry.py`) | Same line carries masked question, answer length, model, prompt version, tokens, latency, cost, refusal and guardrail flag. CloudWatch metrics, dashboard and alarm wait for an AWS deployment. |
| 2026-12-17 | Masks UK phone numbers and "reference numbers" (2–4 letters + 6 or more digits) instead of policy numbers | Lecture corpus has no policy numbers; the same pattern covers student, account and policy IDs. |
| 2026-12-17 | Phase 7 (AWS deploy: RDS pgvector, Secrets Manager, CloudWatch dashboard and alarm, staging eval) skipped | Owner's choice: the project stays free and local; an always-on RDS database alone costs roughly USD 15–30 a month. Kept on the README roadmap. |
| 2026-12-17 | Slides average ~65 tokens of text per page, so most pages fit in one chunk | 500-token chunks are an upper bound, not a target; expected ~550 chunks, above the 300 minimum. Diagrams (state charts, timing) carry no extractable text and will not be searchable. |
