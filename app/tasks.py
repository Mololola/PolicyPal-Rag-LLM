from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from rag.db import TaskRow


class NewTask(BaseModel):
    # Titles come from the agent as well as from people, so cap them instead of trusting the model.
    title: str = Field(min_length=1, max_length=200, description="Short description of what to do")


class Task(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    created_at: datetime


def list_tasks(session: Session) -> list[Task]:
    return [Task.model_validate(row) for row in session.scalars(select(TaskRow).order_by(TaskRow.id))]


def create_task(session: Session, title: str) -> Task:
    row = TaskRow(title=title)
    session.add(row)
    session.commit()
    return Task.model_validate(row)
