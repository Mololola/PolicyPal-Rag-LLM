import logging
import re
from functools import cache
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from rag.chunker import count_tokens
from rag.config import (ANSWER_MODEL, ASSISTANT_ROLE, DOCUMENTS, EMBEDDING_MODEL, PROMPT_VERSION, REFUSAL_MESSAGE,
                        SUBJECT)
from rag.llm import cost_usd
from rag.retriever import RetrievedChunk

PROMPTS_DIR = Path(__file__).parent.parent / "prompts"
# Matches [2] and [1, 3], with the whitespace before it so a removed citation leaves no gap.
_CITATION = re.compile(r"\s*\[(\d+(?:\s*,\s*\d+)*)\]")

log = logging.getLogger(__name__)


class Citation(BaseModel):
    passage: int
    file_name: str
    lecture: str
    page: int
    chunk_id: int


class Answer(BaseModel):
    answer: str
    citations: list[Citation]
    refused: bool
    prompt_version: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    # Set when an output guardrail changed the answer, e.g. "no_citation".
    guardrail: str | None = None


@cache
def load_prompt(name: str, version: str) -> str:
    return (PROMPTS_DIR / f"{name}_{version}.md").read_text(encoding="utf-8")


def system_prompt(name: str, version: str) -> str:
    """A system prompt with the configured role, documents and refusal sentence filled in."""
    # str.replace, not str.format: prompts may contain literal braces.
    prompt = load_prompt(name, version)
    for field, value in {"assistant_role": ASSISTANT_ROLE, "documents": DOCUMENTS, "subject": SUBJECT,
                         "refusal_message": REFUSAL_MESSAGE}.items():
        prompt = prompt.replace("{" + field + "}", value)
    return prompt


def build_context(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(
        f'[{number}] (Lecture {c.lecture} "{c.title}", slide {c.page})\n{c.content}'
        for number, c in enumerate(chunks, start=1)
    )


def resolve_citations(text: str, chunks: list[RetrievedChunk]) -> tuple[str, list[Citation]]:
    """Map each [n] to its retrieved chunk; drop numbers that point at no passage."""
    citations: dict[int, Citation] = {}

    def replace(match: re.Match) -> str:
        numbers = [int(n) for n in match.group(1).split(",")]
        valid = [n for n in numbers if 1 <= n <= len(chunks)]
        for n in set(numbers) - set(valid):
            log.warning("removed citation [%d]: only %d passages were retrieved", n, len(chunks))
        for n in valid:
            c = chunks[n - 1]
            citations.setdefault(n, Citation(passage=n, file_name=c.file_name, lecture=c.lecture, page=c.page, chunk_id=c.id))
        return f" [{', '.join(map(str, valid))}]" if valid else ""

    return _CITATION.sub(replace, text).strip(), list(citations.values())


def generate_answer(question: str, chunks: list[RetrievedChunk], llm: BaseChatModel, model: str = ANSWER_MODEL) -> Answer:
    embedding_cost = cost_usd(EMBEDDING_MODEL, count_tokens(question), 0)
    answer = Answer(answer=REFUSAL_MESSAGE, citations=[], refused=True, prompt_version=PROMPT_VERSION,
                    model=model, input_tokens=0, output_tokens=0, cost_usd=embedding_cost)
    if not chunks:
        return answer  # out of scope: no model call, no generation cost

    system = system_prompt("answer_system", PROMPT_VERSION)
    user = f"Context passages:\n\n{build_context(chunks)}\n\nQuestion: {question}"
    reply = llm.invoke([SystemMessage(system), HumanMessage(user)])

    usage = reply.usage_metadata or {}
    answer.input_tokens = usage.get("input_tokens", 0)
    answer.output_tokens = usage.get("output_tokens", 0)
    answer.cost_usd += cost_usd(model, answer.input_tokens, answer.output_tokens)

    text = reply.text.strip()
    if REFUSAL_MESSAGE in text:
        return answer
    text, citations = resolve_citations(text, chunks)
    # An answer that cites nothing cannot be checked against the documents, so it is not shown.
    if not citations:
        log.warning("guardrail=no_citation: answer replaced with the refusal message")
        answer.guardrail = "no_citation"
        return answer
    answer.answer, answer.citations, answer.refused = text, citations, False
    return answer
