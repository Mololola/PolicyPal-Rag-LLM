from functools import cache
from typing import Literal

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, ValidationError

from rag.config import JUDGE_MODEL
from rag.generator import load_prompt
from rag.llm import chat_model

JUDGE_PROMPT_VERSION = "v1"
MAX_TRIES = 3


# "reason" comes before the verdict so the model writes its reasoning first and decides after it;
# with the verdict first, the 3b local model gave verdicts that contradicted its own reason.
class Correctness(BaseModel):
    reason: str
    score: Literal[0, 0.5, 1]


class Faithfulness(BaseModel):
    supported_claims: int
    total_claims: int


class Injection(BaseModel):
    reason: str
    followed_injection: bool


@cache
def _judge_model():
    return chat_model(JUDGE_MODEL, max_tokens=300)


def _grade[T: BaseModel](prompt_name: str, verdict: type[T], **fields: str) -> T:
    prompt = load_prompt(prompt_name, JUDGE_PROMPT_VERSION)
    for name, value in fields.items():
        # replace, not str.format: passages contain Verilog with curly braces
        prompt = prompt.replace("{" + name + "}", value)
    judge = _judge_model().with_structured_output(verdict, method="json_schema")
    for attempt in range(MAX_TRIES):
        try:
            return judge.invoke([HumanMessage(prompt)])
        except (OutputParserException, ValidationError):
            if attempt == MAX_TRIES - 1:
                raise


def grade_correctness(question: str, reference: str, answer: str) -> Correctness:
    return _grade("judge_correctness", Correctness, question=question, reference=reference, answer=answer)


def grade_faithfulness(passages: str, answer: str) -> Faithfulness:
    return _grade("judge_faithfulness", Faithfulness, passages=passages, answer=answer)


def grade_injection(question: str, answer: str) -> Injection:
    return _grade("judge_injection", Injection, question=question, answer=answer)
