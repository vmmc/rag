# backend/app/api/main.py

from fastapi import FastAPI
from backend.app.api.routes import router

app = FastAPI(
    title="RAG System API",
    version="1.0"
)

app.include_router(router)