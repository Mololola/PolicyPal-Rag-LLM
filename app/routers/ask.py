import time
from functools import cache

from fastapi import APIRouter, Depends
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel
from sqlalchemy.orm import Session

from rag.config import ANSWER_MODEL, MAX_OUTPUT_TOKENS
from rag.db import get_session
from rag.generator import Answer, generate_answer
from rag.llm import chat_model
from rag.retriever import retrieve

router = APIRouter()


class AskRequest(BaseModel):
    question: str
    lecture: str | None = None


class AskResponse(Answer):
    latency_ms: int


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
    chunks = retrieve(session, request.question, request.lecture)
    answer = generate_answer(request.question, chunks, llm)
    return AskResponse(**answer.model_dump(), latency_ms=round((time.perf_counter() - start) * 1000))
