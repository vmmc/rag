
class RetrievalAgent:
    def __init__(self, store, embedder):
        self.store = store
        self.embedder = embedder

    def retrieve(self, query: str, top_k: int = 5):
        query_embedding = self.embedder.embed(query)
        results = self.store.search(query_embedding, query, top_k=top_k)
        return results