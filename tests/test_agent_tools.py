import json
from datetime import UTC, datetime

import pytest
from langchain_core.messages import ToolCall

from agent import tools
from agent.tools import Passage, make_tools
from app.tasks import Task
from rag.retriever import RetrievedChunk

SLIDE = RetrievedChunk(id=1, content="A metastable state is neither 0 nor 1.", page=12, file_name="Lecture 8.pdf",
                       course="ELEC473", lecture="8", title="Metastability", similarity=0.8)
TASK = Task(id=7, title="Revise synchronisers", created_at=datetime(2026, 12, 17, tzinfo=UTC))


@pytest.fixture
def by_name(monkeypatch):
    calls = {}
    monkeypatch.setattr(tools, "retrieve", lambda session, question, lecture: calls.setdefault("retrieve", (question, lecture)) and [SLIDE])
    monkeypatch.setattr(tools.tasks, "list_tasks", lambda session: [TASK])
    monkeypatch.setattr(tools.tasks, "create_task", lambda session, title: TASK.model_copy(update={"title": title}))
    return {t.name: t for t in make_tools(session=None)}, calls


def run(tool, args: dict):
    """Invoke the tool the way the agent does, returning what the model reads and the typed result."""
    message = tool.invoke(ToolCall(name=tool.name, args=args, id="call-1", type="tool_call"))
    return json.loads(message.content), message.artifact


def test_search_lectures_returns_passages(by_name):
    named, calls = by_name
    seen, passages = run(named["search_lectures"], {"question": "What is metastability?", "lecture": "8"})
    assert calls["retrieve"] == ("What is metastability?", "8")
    assert passages == [Passage(lecture="8", title="Metastability", slide=12, content=SLIDE.content)]
    assert seen[0]["slide"] == 12


def test_list_tasks_returns_tasks(by_name):
    named, _ = by_name
    seen, result = run(named["list_tasks"], {})
    assert result == [TASK]
    assert seen[0]["title"] == "Revise synchronisers"


def test_create_task_returns_the_new_task(by_name):
    named, _ = by_name
    seen, result = run(named["create_task"], {"title": "Call the lab"})
    assert isinstance(result, Task) and result.title == "Call the lab"
    assert seen["id"] == 7


def test_empty_lecture_searches_all_lectures(by_name):
    named, calls = by_name
    run(named["search_lectures"], {"question": "metastability", "lecture": ""})
    assert calls["retrieve"] == ("metastability", None)


def test_repeated_create_task_adds_the_task_once(by_name, monkeypatch):
    named, _ = by_name
    created = []
    monkeypatch.setattr(tools.tasks, "create_task", lambda session, title: created.append(title) or TASK)
    run(named["create_task"], {"title": "Call the lab"})
    run(named["create_task"], {"title": "Call the lab"})
    assert created == ["Call the lab"]


def test_create_task_rejects_an_empty_title(by_name):
    named, _ = by_name
    with pytest.raises(ValueError):
        named["create_task"].invoke({"title": ""})
