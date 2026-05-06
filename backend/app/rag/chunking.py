# backend/app/rag/chunking.py

import re
from typing import List


def split_sentences(text: str) -> List[str]:
    return re.split(r'(?<=[.!?])\s+', text.strip())


def chunk_text(text: str, max_sentences: int = 5, overlap: int = 1) -> List[str]:
    sentences = split_sentences(text)

    chunks = []
    i = 0

    while i < len(sentences):
        chunk = sentences[i:i + max_sentences]
        chunks.append(" ".join(chunk))
        i += max_sentences - overlap  # overlap for context continuity


    return chunks