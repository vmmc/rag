# backend/app/rag/retriever.py

import chromadb
import numpy as np
from rank_bm25 import BM25Okapi
from typing import List, Dict, Any, Tuple


class ChromaVectorStore:
    """
    Vector store using ChromaDB (persistent + scalable).
    """

    def __init__(self, path: str = "./data/vector_store", collection_name: str = "rag"):
        self.client = chromadb.PersistentClient(path=path)

        self.collection = self.client.get_or_create_collection(
            name=collection_name
        )

        # BM25 state
        self.ids = []
        self.id_to_idx = {}
        self.texts = []
        self.tokenized_corpus = []
        self.bm25 = None

        self._load_existing_documents()

    def _load_existing_documents(self):
        """
        Load all stored documents from Chroma to rebuild BM25 index.
        """

        data = self.collection.get(include=["documents"])

        self.texts = data.get("documents", [])
        self.ids = data.get("ids", [])

        if self.texts:
            self.tokenized_corpus = [t.lower().split() for t in self.texts]
            self.bm25 = BM25Okapi(self.tokenized_corpus)

        self.id_to_idx = {id_: i for i, id_ in enumerate(self.ids)}

    # ----------------------------
    # ADD (ingestion)
    # ----------------------------
    def add(self, texts: List[str], embeddings: List[List[float]], ids: List[str]) -> None:
        """
        Store chunks + embeddings in ChromaDB.
        """

        self.collection.add(
            documents=texts,
            embeddings=embeddings,
            ids=ids
        )

        # -------------------------
        # BM25 index update
        # -------------------------
        self.texts.extend(texts)
        self.ids.extend(ids)

        self.tokenized_corpus = [t.lower().split() for t in self.texts]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

        self.id_to_idx = {id_: i for i, id_ in enumerate(self.ids)}

    # ----------------------------
    # SEARCH (retrieval)
    # ----------------------------''
    def search(
        self,
        query_embedding: List[float],
        query_text: str,
        top_k: int = 3,
        prefetch_k: int = 10
    ) -> List[Tuple[str, float]]:

        if self.bm25 is None:
            return []

        # -----------------------------
        # 1. VECTOR SEARCH
        # -----------------------------
        vec_results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=prefetch_k
        )

        vec_texts = vec_results["documents"][0]
        vec_ids = vec_results["ids"][0]
        vec_distances = vec_results["distances"][0]

        vec_scores = np.array([1 - d for d in vec_distances])
        if vec_scores.max() > 0:
            vec_scores = vec_scores / vec_scores.max()

        vec_dict = {
            id_: (text, vec_scores[i])
            for i, (id_, text) in enumerate(zip(vec_ids, vec_texts))
        }

        # -----------------------------
        # 2. BM25 SEARCH (GLOBAL)
        # -----------------------------
        tokenized_query = query_text.lower().split()
        bm25_scores = np.array(self.bm25.get_scores(tokenized_query))

        if bm25_scores.max() > 0:
            bm25_scores = bm25_scores / bm25_scores.max()

        # take top-k BM25 indices
        bm25_top_idx = np.argsort(bm25_scores)[::-1][:prefetch_k]

        bm25_dict = {
            self.ids[i]: (self.texts[i], bm25_scores[i])
            for i in bm25_top_idx
        }

        # -----------------------------
        # 3. UNION (true hybrid)
        # -----------------------------
        all_ids = set(vec_dict.keys()) | set(bm25_dict.keys())

        alpha = 0.7
        beta = 0.3

        fused = []

        for id_ in all_ids:
            text = None

            v_score = 0.0
            b_score = 0.0

            if id_ in vec_dict:
                text, v_score = vec_dict[id_]

            if id_ in bm25_dict:
                text, b_score = bm25_dict[id_]

            final_score = alpha * v_score + beta * b_score
            if text is not None:
                fused.append((text, final_score))

        # -----------------------------
        # 4. RERANK (your layer)
        # -----------------------------
        reranked = self._rerank(query_text, fused)

        return reranked[:top_k]

    # ----------------------------
    # RERANKER (keep yours, fixed)
    # ----------------------------
    def _rerank(self, query: str, candidates: List[Tuple[str, float]]) -> List[Tuple[str, float]]:

        query_terms = set(query.lower().split())
        reranked = []

        for text, score in candidates:
            text_terms = set(text.lower().split())
            overlap = len(query_terms & text_terms)

            final_score = score + 0.1 * overlap

            reranked.append((text, final_score))

        reranked.sort(key=lambda x: x[1], reverse=True)

        return reranked


class InMemoryVectorStore:
    """
    Simple vector store for RAG.
    Stores embeddings + text in memory.
    """

    def __init__(self):
        self.vectors: List[List[float]] = []
        self.texts: List[str] = []

    def add(self, texts: List[str], embeddings: List[List[float]]) -> None:
        """
        Store chunks and their embeddings.
        """
        self.texts.extend(texts)
        self.vectors.extend(embeddings)

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    def search(self, query_embedding: List[float], top_k: int = 3, prefetch_k: int = 10) -> List[Tuple[str, float]]:
        """
        Returns top-k most relevant chunks.
        """

        if not self.vectors:
            return []

        query_vec = np.array(query_embedding)

        scores = []

        for text, vec in zip(self.texts, self.vectors):
            vec_np = np.array(vec)
            score = self._cosine_similarity(query_vec, vec_np)
            scores.append((text, score))

        # sort by similarity (descending)
        scores.sort(key=lambda x: x[1], reverse=True)

        candidates = scores[:prefetch_k]

        reranked = rerank(query_text, candidates)

        return reranked[:top_k]

    def rerank(query: str, candidates: List[tuple]) -> List[tuple]:
        """
        Simple heuristic reranker:
        boosts keyword overlap with query
        """

        query_terms = set(query.lower().split())

        reranked = []

        for text, score in candidates:
            text_terms = set(text.lower().split())

            overlap = len(query_terms & text_terms)

            # combine semantic + lexical signal
            final_score = score + 0.1 * overlap

            reranked.append((text, final_score))

        reranked.sort(key=lambda x: x[1], reverse=True)

        return reranked



def test():
    from embeddings import EmbeddingModel
    
    store = InMemoryVectorStore()
    embedder = EmbeddingModel()

    # 1. sample documents
    docs = [
        "Paris is the capital of France",
        "Berlin is the capital of Germany",
        "Madrid is the capital of Spain",
        "Python is a programming language",
    ]

    # 2. embed docs
    doc_embeddings = [embedder.embed(d) for d in docs]

    # 3. store them
    store.add(docs, doc_embeddings)

    # 4. query
    query = "What is the capital of the country between spain and germany?"
    query_embedding = embedder.embed(query)
    
    # 5. search
    results = store.search(query_embedding, top_k=3)

    # 6. print results
    print("\nTOP RESULTS:\n")
    for text, score in results:
        print(f"{score:.4f} -> {text}")


def test_chroma():
    from backend.app.rag.embeddings import EmbeddingModel

    store = ChromaVectorStore()
    embedder = EmbeddingModel()

    docs = [
        "Paris is the capital of France",
        "Berlin is the capital of Germany",
        "Madrid is the capital of Spain",
        "Python is a programming language",
    ]

    doc_embeddings = [embedder.embed(d) for d in docs]

    ids = [f"doc_{i}" for i in range(len(docs))]

    store.add(docs, doc_embeddings, ids)

    query = "What is the capital of the country between spain and germany?"
    query_embedding = embedder.embed(query)

    results = store.search(
        query_embedding=query_embedding,
        query_text=query,
        top_k=3
    )

    print("\nTOP RESULTS:\n")

    for text, score in results:
        print(f"{score:.4f} -> {text}")
