from fastapi import APIRouter

from backend.app.api.schemas import IngestRequest, ChatRequest, ChatResponse
from backend.app.rag.retriever import ChromaVectorStore
from backend.app.rag.ingestion import IngestionPipeline
from backend.app.services.chat_service import ChatService


router = APIRouter()

# shared single instances (OK for now in dev)
store = ChromaVectorStore()
ingestion = IngestionPipeline(store)
chat_service = ChatService(store)


# ------------------------
# HEALTH
# ------------------------
@router.get("/health")
def health():
    return {
        "status": "ok",
        "vector_db": "chroma",
    }


# ------------------------
# INGEST
# ------------------------
@router.post("/ingest")
def ingest(req: IngestRequest):

    ingestion.ingest_text(req.text)

    count = store.collection.count()

    return {
        "status": "ingested",
        "chunks_in_db": count
    }


# ------------------------
# CHAT
# ------------------------
@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):

    result = chat_service.chat(req.query)

    return result