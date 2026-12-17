from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.routers import agent, ask, tasks

CHAT_PAGE = Path(__file__).parent / "static" / "index.html"

app = FastAPI(title="PolicyPal: ELEC473 lecture assistant")
app.include_router(ask.router)
app.include_router(agent.router)
app.include_router(tasks.router)


@app.get("/", include_in_schema=False)
def chat_page() -> FileResponse:
    return FileResponse(CHAT_PAGE)
