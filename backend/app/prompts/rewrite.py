def build_rewrite_prompt(query: str) -> str:
    return f"""
Rewrite the user query into a clear, search-optimized question.

User query:
{query}

Return only the rewritten query.
"""