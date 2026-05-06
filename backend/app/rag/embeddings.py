# backend/app/rag/embeddings.py

import os
from typing import List
from dotenv import load_dotenv
from google import genai

load_dotenv()


class EmbeddingModel:
    """
    Clean wrapper around Gemini embeddings.
    No side effects on import.
    """

    def __init__(self, model: str = "gemini-embedding-2") -> None:
        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        self.model = model

    def list_models(self):
        return self.client.models.list()

    def embed(self, text: str) -> List[float]:
        """
        Embed a single text chunk using Gemini SDK.
        """

        result = self.client.models.embed_content(
            model=self.model,
            contents=text
        )

        return result.embeddings[0].values

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Embed multiple texts (simple loop for reliability).
        """
        return [self.embed(t) for t in texts]