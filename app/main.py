from fastapi import FastAPI

from app.routers import ask

app = FastAPI(title="PolicyPal: ELEC473 lecture assistant")
app.include_router(ask.router)
