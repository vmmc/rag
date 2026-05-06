# backend/app/rag/ingestion.py

from typing import List
import hashlib
from backend.app.rag.chunking import chunk_text
from backend.app.rag.embeddings import EmbeddingModel
from backend.app.rag.retriever import InMemoryVectorStore
from backend.app.rag.retriever import ChromaVectorStore


class InMemoryIngestionPipeline:
    """
    Orchestrates ingestion:
    text → chunks → embeddings → vector store
    """

    def __init__(self, store: InMemoryVectorStore):
        self.store = store
        self.embedder = EmbeddingModel()

    def ingest_text(self, text: str) -> None:
        # 1. chunk text
        chunks: List[str] = chunk_text(text)

        if not chunks:
            return

        # 2. embed chunks
        embeddings = self.embedder.embed_batch(chunks)

        # 3. store in vector DB
        self.store.add(chunks, embeddings)


class IngestionPipeline:
    """
    Orchestrates ingestion:
    text → chunks → embeddings → vector store
    """

    def __init__(self, store: ChromaVectorStore):
        self.store = store
        self.embedder = EmbeddingModel()

    # ----------------------------
    # stable ID generator
    # ----------------------------
    def _make_id(self, text: str, idx: int) -> str:
        raw = f"{text}_{idx}"
        return hashlib.md5(raw.encode()).hexdigest()

    # ----------------------------
    # main ingestion
    # ----------------------------
    def ingest_text(self, text: str) -> None:

        # 1. chunk text
        chunks: List[str] = chunk_text(text)

        if not chunks:
            return

        # 2. generate IDs
        ids = [self._make_id(chunk, i) for i, chunk in enumerate(chunks)]

        # 3. check what already exists in Chroma
        existing = self.store.collection.get(ids=ids)
        existing_ids = set(existing["ids"])

        # 4. filter only new chunks
        new_chunks = []
        new_embeddings = []
        new_ids = []

        for chunk, chunk_id in zip(chunks, ids):

            if chunk_id in existing_ids:
                continue

            new_chunks.append(chunk)
            new_ids.append(chunk_id)

        if not new_ids:
            return  # nothing new to ingest

        # 5. embed ONLY new chunks
        new_embeddings = self.embedder.embed_batch(new_chunks)

        # 6. store in vector DB
        self.store.add(
            texts=new_chunks,
            embeddings=new_embeddings,
            ids=new_ids
        )