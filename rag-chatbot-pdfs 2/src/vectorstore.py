"""Vector store wrapper around Chroma.

We isolate Chroma here so swapping in Pinecone / Weaviate / pgvector later
is a small, contained change.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

from .config import Settings


def _embeddings(settings: Settings):
    """Lazy import so unit tests don't require the OpenAI SDK."""
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=settings.embed_model,
        api_key=settings.openai_api_key,
    )


def get_vectorstore(settings: Settings):
    """Return a persisted Chroma client with our embedding function attached."""
    from langchain_chroma import Chroma

    Path(settings.persist_dir).mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name="pdf_rag",
        embedding_function=_embeddings(settings),
        persist_directory=settings.persist_dir,
    )


def index_documents(documents: Sequence, settings: Settings) -> int:
    """Add documents to the vector store. Returns the count added."""
    if not documents:
        return 0
    vs = get_vectorstore(settings)
    vs.add_documents(list(documents))
    return len(documents)


def retrieve(query: str, settings: Settings) -> List:
    """Return the top-k retrieved documents for a query."""
    vs = get_vectorstore(settings)
    return vs.similarity_search(query, k=settings.top_k)
