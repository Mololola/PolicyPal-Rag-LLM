import time
from functools import cache

from fastapi import APIRouter, Depends
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from agent.graph import AGENT_PROMPT_VERSION, MAX_STEPS, build_graph
from agent.tools import make_tools
from rag.config import AGENT_MODEL, MAX_OUTPUT_TOKENS
from rag.db import get_session
from rag.guardrails import RATE_LIMIT_PER_MINUTE, RateLimiter, clean_question
from rag.llm import chat_model, cost_usd
from rag.telemetry import log_request

router = APIRouter()
SUMMARY_CHARS = 200


class AgentRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"message": "What is metastability? Add a task to revise synchronisers."}]})
    message: str


class Step(BaseModel):
    tool: str
    args: dict
    result: str


class AgentResponse(BaseModel):
    answer: str
    steps: list[Step]


@cache
def get_agent_model() -> BaseChatModel:
    return chat_model(AGENT_MODEL, MAX_OUTPUT_TOKENS)


def summarise(result: str) -> str:
    return result if len(result) <= SUMMARY_CHARS else result[:SUMMARY_CHARS] + "…"


rate_limit = RateLimiter(RATE_LIMIT_PER_MINUTE)


@router.post("/agent", dependencies=[Depends(rate_limit)])
def run_agent(request: AgentRequest, session: Session = Depends(get_session),
              llm: BaseChatModel = Depends(get_agent_model)) -> AgentResponse:
    start = time.perf_counter()
    message = clean_question(request.message)
    graph = build_graph(llm, make_tools(session))
    messages = graph.invoke({"messages": [HumanMessage(message)]})["messages"]

    results = {m.tool_call_id: m.text for m in messages if isinstance(m, ToolMessage)}
    calls = [call for m in messages if isinstance(m, AIMessage) for call in m.tool_calls]
    steps = [Step(tool=c["name"], args=c["args"], result=summarise(results[c["id"]])) for c in calls if c["id"] in results]

    last = messages[-1]
    answer = f"I stopped after {MAX_STEPS} steps without finishing." if last.tool_calls else last.text

    usage = [m.usage_metadata or {} for m in messages if isinstance(m, AIMessage)]
    input_tokens = sum(u.get("input_tokens", 0) for u in usage)
    output_tokens = sum(u.get("output_tokens", 0) for u in usage)
    log_request("/agent", message, model=AGENT_MODEL, prompt_version=AGENT_PROMPT_VERSION, tools=[s.tool for s in steps],
                stopped_at_step_limit=bool(last.tool_calls), answer_chars=len(answer), input_tokens=input_tokens,
                output_tokens=output_tokens, cost_usd=cost_usd(AGENT_MODEL, input_tokens, output_tokens),
                latency_ms=round((time.perf_counter() - start) * 1000))
    return AgentResponse(answer=answer, steps=steps)
