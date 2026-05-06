def build_reasoning_prompt(query: str, context: str) -> str:
    return f"""
You are a helpful assistant.

Use ONLY the context below.

Context:
{context}

Question:
{query}

Answer clearly and concisely.
"""