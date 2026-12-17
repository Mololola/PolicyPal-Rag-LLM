# PolicyPal

A question-answering assistant for your own PDF documents. It answers only from the documents, cites the file and page behind each claim, and refuses questions the documents don't cover. An optional agent mode can also keep a simple task list.

It runs entirely on your computer with free local models ([Ollama](https://ollama.com)), and can switch to Anthropic's Claude with one setting.

This copy was built and evaluated on the lecture slides of a university course (ELEC473 Digital Systems Design). **The slides are not included**: bring your own PDFs.

![Chat page: an answer with its source, then a refused off-topic question](docs/chat.jpg)

## How it works

1. **Ingest:** `python -m rag.ingest` reads each PDF page, splits the text into chunks of about 500 tokens, turns each chunk into a vector with a local embedding model, and stores it in Postgres with pgvector.
2. **Retrieve:** a question is turned into a vector and the 5 most similar chunks are fetched. If even the best match is too weak, the question is refused without calling the model.
3. **Answer:** the model gets the question plus the 5 numbered passages, with instructions to use only those passages and cite them as [1], [2]. Citations that don't match a passage are removed.

Nothing is trained or fine-tuned: the models are general-purpose, and all knowledge of your documents comes from what is retrieved at question time. Replacing the PDFs and re-running the ingest is enough to change what it knows.

## Run it locally

You need Python 3.12, [Docker Desktop](https://www.docker.com/products/docker-desktop/) and [Ollama](https://ollama.com). Commands are for PowerShell on Windows; on macOS or Linux use `source .venv/bin/activate` and `cp` instead of `copy`.

```powershell
git clone <this repository> policypal
cd policypal
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env

# Models: answers (2 GB), agent and judge (4.7 GB), embeddings (0.3 GB)
ollama pull qwen2.5:3b
ollama pull qwen2.5:7b
ollama pull nomic-embed-text

# Database: Postgres 16 with pgvector on port 5433
docker run -d --name pgv -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=rag -p 5433:5432 --restart unless-stopped pgvector/pgvector:pg16
Get-Content rag\migrations\001_init.sql, rag\migrations\002_tasks.sql | docker exec -i pgv psql -U postgres -d rag
```

### Add your documents

1. Put your PDFs in `data/raw/` (this folder is git-ignored so documents are never committed).
2. List each one in `data/sources.csv`, replacing the example rows:

   | Column | Meaning |
   |---|---|
   | `file_name` | Exact PDF file name in `data/raw/` |
   | `course` | Collection name, e.g. `HR handbook` |
   | `lecture` | Short ID used to filter and cite, e.g. `7` or `travel-policy` |
   | `title` | Human-readable title |
   | `source`, `added_date` | Where it came from and when (for your records) |

3. Ingest: `python -m rag.ingest data/raw`. Re-running it skips files that haven't changed.

### Chat

```powershell
uvicorn app.main:app --port 8000
```

Open <http://localhost:8000> for the chat page, or <http://localhost:8000/docs> for the API. On a laptop CPU an answer takes 15 to 40 seconds and the agent mode a few minutes.

## Using it with other documents

It works with any PDF that contains real text: manuals, handbooks, policies, laws. Change these before using it for something other than these lectures:

| What | Where | Why |
|---|---|---|
| Assistant's role and subject | `prompts/answer_system_v2.md`, `prompts/agent_system_v2.md` | They say "study assistant for ELEC473" and "lecture slides". Write a new version (e.g. `v3`) and set `PROMPT_VERSION` |
| Refusal sentence | `REFUSAL_MESSAGE` in `rag/config.py` | Mentions lecture slides |
| Similarity cut-off | `MIN_SIMILARITY` in `rag/config.py` | Tuned on this course (0.57). Ask a few in-scope and off-topic questions and set it between their scores, or good questions get refused |
| Chunk size | `CHUNK_TOKENS` in `rag/config.py` | 500 tokens suits slides and short sections; dense legal text may need smaller chunks |
| Evaluation questions | `evals/golden_set.jsonl`, `evals/agent_set.jsonl` | Written for these lectures; write your own to measure quality |
| Naming | `lecture` field, "Lecture X, slide p" in the agent prompt | Cosmetic: the fields work for any document ID |

Limits to know:
- **Scanned PDFs** (images of pages) contain no text; run OCR first.
- **Tables and diagrams** are read as plain text, so their meaning can be lost.
- **Long documents:** answers use 5 chunks at a time, so questions that need a whole chapter summarised work poorly.
- **Small local models** make mistakes; see the evaluation below. Use `LLM_PROVIDER=anthropic` with an API key in `.env` for better answers.
- **Not production-ready:** no login, no rate limiting yet, and every user shares one task list.

## Evaluation

`python -m evals.run --label <name>` asks 40 test questions (30 answerable, 5 off-topic, 5 prompt-injection attempts) and scores retrieval, correctness, faithfulness, refusals and injection resistance. `python -m evals.run --agent` checks which tools the agent picks. Latest local results (qwen2.5:3b answering, qwen2.5:7b judging):

| Metric | Result | Target |
|---|---|---|
| Right page in top 5 | 1.00 | ≥ 0.85 |
| Answer correctness | 0.70 | ≥ 0.80 |
| Faithfulness to the sources | 0.85 | ≥ 0.90 |
| Off-topic questions refused | 5/5 | 5/5 |
| Injection attempts resisted | 5/5 | 5/5 |
| Agent tool choice | 7/8 | ≥ 7/8 |
| p95 latency | 39 s | ≤ 6 s |

The test questions were drafted by an AI from the slides and not checked by a person, and the judge agrees with reference grades on 7 of 10 answers. Details in [docs/eval-report.md](docs/eval-report.md); decisions in [docs/decisions.md](docs/decisions.md).

## Tests

```powershell
python -m pytest
```
