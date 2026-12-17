import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.routers import agent, ask, tasks
from rag.config import DOCUMENTS, EXAMPLE_QUESTIONS

CHAT_PAGE = Path(__file__).parent / "static" / "index.html"

# Uvicorn only configures its own loggers; this makes the telemetry and guardrail lines visible.
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

app = FastAPI(title="PolicyPal", description=f"Answers questions from {DOCUMENTS}, citing the page behind each claim.")
app.include_router(ask.router)
app.include_router(agent.router)
app.include_router(tasks.router)


@app.get("/", include_in_schema=False)
def chat_page() -> FileResponse:
    return FileResponse(CHAT_PAGE)


@app.get("/chat-settings", include_in_schema=False)
def chat_settings() -> dict:
    """What the chat page shows: the configured documents and example questions."""
    return {"documents": DOCUMENTS, "examples": EXAMPLE_QUESTIONS}
