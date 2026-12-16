# Decisions that differ from the original plan

| Date | Decision | Why |
|---|---|---|
| 2026-12-16 | Standalone repo instead of extending `aws-secure-platform` | That project does not exist yet. A small `/tasks` API will live here for the agent; AWS deployment (Phase 7) waits for it. |
| 2026-12-16 | Develop with free local models (Ollama `qwen2.5:3b`), switch to Anthropic only for the final eval runs via `LLM_PROVIDER=anthropic` | Zero API cost during development. The switch is one environment variable. |
| 2026-12-16 | Embeddings: Ollama `nomic-embed-text` (768 dims) instead of OpenAI `text-embedding-3-small` (1536), kept permanently | Free; Anthropic has no embeddings API, so no OpenAI account is needed at all. Schema uses `vector(768)`. |
| 2026-12-16 | Final model: `claude-haiku-5-5` for answers and judge | Cheapest current Claude model (USD 0.10 / 0.50 per MTok). Sonnet 5.5 is available in config if quality falls short. |
| 2026-12-16 | `TEMPERATURE` is sent to Ollama only | Current Claude models return HTTP 400 for a non-default temperature. |
