
class RAGAgentSystem:
    def __init__(self, rewrite_agent, retrieval_agent, reasoning_agent):
        self.rewrite = rewrite_agent
        self.retrieve = retrieval_agent
        self.reason = reasoning_agent

    def run(self, query: str):
        # 1. rewrite
        rewritten = query # self.rewrite.rewrite(query)

        # 2. retrieve
        results = self.retrieve.retrieve(rewritten)

        # 3. build context
        context = "\n\n".join([t for t, _ in results])

        # 4. reason
        answer = self.reason.answer(rewritten, context)

        return {
            "original_query": query,
            "rewritten_query": rewritten,
            "answer": answer,
            "retrieved_chunks": results
        }