# backend/app/services/chat_service.py

import os
from dotenv import load_dotenv
from typing import List, Tuple

from backend.app.rag.embeddings import EmbeddingModel
from backend.app.rag.retriever import InMemoryVectorStore
from backend.app.api.schemas import ChatResponse, RetrievedChunk

from backend.app.agents.rag_system import RAGAgentSystem
from backend.app.agents.query_rewriting import QueryRewritingAgent
from backend.app.agents.retrieval import RetrievalAgent
from backend.app.agents.reasoning import ReasoningAgent

from google import genai

load_dotenv()


class ChatService:
    def __init__(self, store: InMemoryVectorStore):
        self.store = store
        self.embedder = EmbeddingModel()

        self.client = genai.Client(
            api_key=os.environ["GEMINI_API_KEY"]
        )

        self.model = "models/gemini-2.5-flash-lite"

        self.rag = RAGAgentSystem(
            QueryRewritingAgent(self.client, self.model),
            RetrievalAgent(self.store, self.embedder),
            ReasoningAgent(self.client, self.model),
        )

    def chat(self, query: str) -> ChatResponse:
        result = self.rag.run(query)

        return ChatResponse(
            answer=result["answer"],
            retrieved_chunks=[
                RetrievedChunk(text=t, score=float(s))
                for t, s in result["retrieved_chunks"]
            ]
        )
