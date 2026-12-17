from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field
from pydantic_core import to_json
from sqlalchemy.orm import Session

from app import tasks
from app.tasks import NewTask, Task
from rag.config import DOCUMENTS
from rag.retriever import retrieve


class Passage(BaseModel):
    lecture: str
    title: str
    slide: int
    content: str


class SearchInput(BaseModel):
    question: str = Field(description="The course question to look up, in plain words")
    lecture: str | None = Field(None, description="Only search this lecture, for example '8' or '2a'. Leave empty to search all lectures")


class NoInput(BaseModel):
    pass


def make_tools(session: Session) -> list[BaseTool]:
    """The agent's tools, bound to one request's database session.

    Each tool gives the model its result as JSON and keeps the typed result as the tool message's artifact.
    """
    created: dict[str, Task] = {}

    @tool(args_schema=SearchInput, response_format="content_and_artifact",
          description=f"Search {DOCUMENTS}. Returns the most relevant passages, each with its lecture and slide "
                      "number. Returns an empty list when the documents do not cover the question.")
    def search_lectures(question: str, lecture: str | None = None) -> tuple[str, list[Passage]]:
        # Small models fill optional arguments with "" instead of leaving them out; "" would match no lecture.
        passages = [Passage(lecture=c.lecture, title=c.title, slide=c.page, content=c.content)
                    for c in retrieve(session, question, lecture or None)]
        return to_json(passages).decode(), passages

    @tool(args_schema=NoInput, response_format="content_and_artifact")
    def list_tasks() -> tuple[str, list[Task]]:
        """List the user's study tasks."""
        result = tasks.list_tasks(session)
        return to_json(result).decode(), result

    @tool(args_schema=NewTask, response_format="content_and_artifact")
    def create_task(title: str) -> tuple[str, Task]:
        """Add a study task to the user's task list. Only use this when the user asks to create or add a task."""
        # Models sometimes repeat the same call in one turn; one request should not add the same task twice.
        if title not in created:
            created[title] = tasks.create_task(session, title)
        return to_json(created[title]).decode(), created[title]

    return [search_lectures, list_tasks, create_task]
