from functools import cache

from fastapi import APIRouter, Depends
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from agent.graph import MAX_STEPS, build_graph
from agent.tools import make_tools
from rag.config import AGENT_MODEL, MAX_OUTPUT_TOKENS
from rag.db import get_session
from rag.llm import chat_model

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


@router.post("/agent")
def run_agent(request: AgentRequest, session: Session = Depends(get_session),
              llm: BaseChatModel = Depends(get_agent_model)) -> AgentResponse:
    graph = build_graph(llm, make_tools(session))
    messages = graph.invoke({"messages": [HumanMessage(request.message)]})["messages"]

    results = {m.tool_call_id: m.text for m in messages if isinstance(m, ToolMessage)}
    calls = [call for m in messages if isinstance(m, AIMessage) for call in m.tool_calls]
    steps = [Step(tool=c["name"], args=c["args"], result=summarise(results[c["id"]])) for c in calls if c["id"] in results]

    last = messages[-1]
    answer = f"I stopped after {MAX_STEPS} steps without finishing." if last.tool_calls else last.text
    return AgentResponse(answer=answer, steps=steps)
