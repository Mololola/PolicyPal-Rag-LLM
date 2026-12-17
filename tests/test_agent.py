from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from agent import tools
from agent.graph import MAX_STEPS
from app.main import app
from app.routers import agent
from app.tasks import Task
from rag.db import get_session
from rag.retriever import RetrievedChunk

SLIDE = RetrievedChunk(id=1, content="A metastable state is neither 0 nor 1.", page=12, file_name="Lecture 8.pdf",
                       course="ELEC473", lecture="8", title="Metastability", similarity=0.8)


def call(name: str, args: dict, n: int) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call-{n}", "type": "tool_call"}])


class ScriptedLLM:
    """Replies with the given messages in order, like a model deciding which tool to call next."""

    def __init__(self, replies: list[AIMessage]):
        self.replies = iter(replies)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return next(self.replies)


@pytest.fixture
def post_agent(monkeypatch):
    created = []
    monkeypatch.setattr(tools, "retrieve", lambda session, question, lecture: [SLIDE])
    monkeypatch.setattr(tools.tasks, "create_task", lambda session, title: created.append(title) or
                        Task(id=len(created), title=title, created_at=datetime(2026, 12, 17, tzinfo=UTC)))

    def no_session():
        yield None

    def post(replies: list[AIMessage]):
        app.dependency_overrides = {get_session: no_session, agent.get_agent_model: lambda: ScriptedLLM(replies)}
        return TestClient(app).post("/agent", json={"message": "What is metastability? Add a task to revise it."}).json()

    yield post, created
    app.dependency_overrides = {}


def test_search_then_create_task_are_reported_in_order(post_agent):
    post, created = post_agent
    body = post([
        call("search_lectures", {"question": "metastability"}, 1),
        call("create_task", {"title": "Revise metastability"}, 2),
        AIMessage("A metastable state is neither 0 nor 1 (Lecture 8, slide 12). I added the task."),
    ])
    assert [s["tool"] for s in body["steps"]] == ["search_lectures", "create_task"]
    assert body["steps"][1]["args"] == {"title": "Revise metastability"}
    assert '"slide":12' in body["steps"][0]["result"]
    assert created == ["Revise metastability"]
    assert body["answer"].endswith("I added the task.")


def test_agent_stops_after_the_step_limit(post_agent):
    post, _ = post_agent
    body = post([call("search_lectures", {"question": "metastability"}, n) for n in range(MAX_STEPS + 5)])
    assert len(body["steps"]) == MAX_STEPS - 1
    assert body["answer"] == f"I stopped after {MAX_STEPS} steps without finishing."
