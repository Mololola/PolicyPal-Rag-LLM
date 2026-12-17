from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app import tasks
from app.tasks import NewTask, Task
from rag.db import get_session

router = APIRouter()


@router.get("/tasks")
def list_tasks(session: Session = Depends(get_session)) -> list[Task]:
    return tasks.list_tasks(session)


@router.post("/tasks", status_code=201)
def create_task(task: NewTask, session: Session = Depends(get_session)) -> Task:
    return tasks.create_task(session, task.title)
