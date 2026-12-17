import time
from functools import cache

from fastapi import APIRouter, Depends, HTTPException
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from rag.config import ANSWER_MODEL, MAX_OUTPUT_TOKENS
from rag.db import get_session
from rag.generator import Answer, generate_answer
from rag.llm import chat_model
from rag.retriever import RetrievedChunk, known_lectures, retrieve

router = APIRouter()


class AskRequest(BaseModel):
    # Shown in the /docs form, so the default request is a real question rather than placeholder strings.
    model_config = ConfigDict(json_schema_extra={"examples": [{"question": "What is metastability?"}]})

    question: str
    lecture: str | None = None
    # The evaluation suite needs the retrieved slides to score retrieval and faithfulness.
    include_context: bool = False


class AskResponse(Answer):
    latency_ms: int
    context: list[RetrievedChunk] | None = None


@cache
def get_answer_model() -> BaseChatModel:
    return chat_model(ANSWER_MODEL, MAX_OUTPUT_TOKENS)


@router.post("/ask")
def ask(
    request: AskRequest,
    session: Session = Depends(get_session),
    llm: BaseChatModel = Depends(get_answer_model),
) -> AskResponse:
    start = time.perf_counter()
    # Without this, a mistyped lecture matches no slides and looks exactly like an out-of-scope question.
    if request.lecture is not None:
        lectures = known_lectures(session)
        if request.lecture not in lectures:
            raise HTTPException(422, f"Unknown lecture {request.lecture!r}. Valid lectures: {', '.join(lectures)}")
    chunks = retrieve(session, request.question, request.lecture)
    answer = generate_answer(request.question, chunks, llm)
    return AskResponse(
        **answer.model_dump(),
        latency_ms=round((time.perf_counter() - start) * 1000),
        context=chunks if request.include_context else None,
    )
