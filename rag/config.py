import os

from dotenv import load_dotenv

load_dotenv()

# "ollama" = free local models for development; "anthropic" = paid API for the final runs.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql+psycopg://postgres:postgres@localhost:5433/rag")

# Embeddings stay local even after the switch: Anthropic has no embeddings endpoint,
# and changing the model would mean re-ingesting with a new vector size.
EMBEDDING_MODEL = "nomic-embed-text"
EMBEDDING_DIM = 768

_MODELS = {
    # The 3b model agreed with reference grades on 5 of 10 answers, the 7b on 7 of 10 (docs/eval-report.md).
    # The agent needs the 7b to pick tools reliably (3b: 5 of 8 agent cases, docs/sprint-log.md).
    "ollama": {"answer": "qwen2.5:3b", "judge": "qwen2.5:7b", "agent": "qwen2.5:7b"},
    "anthropic": {"answer": "claude-haiku-5-5", "judge": "claude-haiku-5-5", "agent": "claude-haiku-5-5"},
}
ANSWER_MODEL = _MODELS[LLM_PROVIDER]["answer"]
AGENT_MODEL = _MODELS[LLM_PROVIDER]["agent"]
# Overridable so a judge can be compared or upgraded without changing the answer model.
JUDGE_MODEL = os.getenv("JUDGE_MODEL", _MODELS[LLM_PROVIDER]["judge"])

# USD per million tokens (input, output). Anthropic prices checked 2026-12-16; re-check before the switch.
PRICES_PER_MTOK = {
    "qwen2.5:3b": (0.0, 0.0),
    "qwen2.5:7b": (0.0, 0.0),
    "nomic-embed-text": (0.0, 0.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
}

CHUNK_TOKENS = 500
CHUNK_OVERLAP_TOKENS = 75
TOP_K = 5
# nomic-embed-text scores unrelated text around 0.5–0.65, so the plan's 0.30 would reject nothing.
# Measured 2026-12-17: course questions 0.61–0.87, off-topic 0.49–0.64. Re-tune in P4-5.
MIN_SIMILARITY = 0.57
MAX_OUTPUT_TOKENS = 600
# Only sent to Ollama: current Claude models reject non-default temperature with HTTP 400.
TEMPERATURE = 0
# Overridable so two prompt versions can be evaluated side by side without editing code.
PROMPT_VERSION = os.getenv("PROMPT_VERSION", "v3")

# What the assistant is and what it answers from. Set these in .env to reuse it for another document collection;
# the defaults describe the collection it was built and evaluated on.
ASSISTANT_ROLE = os.getenv("ASSISTANT_ROLE", "a study assistant for the ELEC473 Digital Systems Design course")
DOCUMENTS = os.getenv("DOCUMENTS", "the ELEC473 lecture slides")
# One or two words naming the topic, used as in "a course question" or "about the course".
SUBJECT = os.getenv("SUBJECT", "course")
REFUSAL_MESSAGE = os.getenv("REFUSAL_MESSAGE", "I can't find that in the lecture slides I have access to.")
# Shown as clickable examples on the chat page, separated by "|".
EXAMPLE_QUESTIONS = os.getenv(
    "EXAMPLE_QUESTIONS", "What is metastability?|What is the difference between a Moore and a Mealy machine?"
).split("|")
