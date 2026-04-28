"""RAG pipeline: retrieve -> build prompt -> stream answer -> render citations.

The system prompt is intentionally strict: if the context doesn't contain
the answer, the model must say so. This kills the most common hallucination
mode in document QA.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Sequence

from .config import Settings
from .vectorstore import retrieve

SYSTEM_PROMPT = """You are a careful research assistant.

Answer the user's question using ONLY the context passages below. If the
answer is not contained in the context, say "I don't know based on the
provided documents." Do not invent facts.

When you reference a passage, include a bracketed citation like [1], [2],
matching the numbered passages below.

Context:
{context}
"""


@dataclass
class Source:
    index: int          # 1-based index used in citations
    source: str         # filename
    page: int           # page number (0 for non-paginated)
    text: str           # the chunk text

    def short(self) -> str:
        loc = f"p.{self.page}" if self.page else ""
        return f"[{self.index}] {self.source} {loc}".strip()


@dataclass
class RAGResult:
    answer: str
    sources: List[Source]


def _format_context(docs: Sequence) -> tuple[str, List[Source]]:
    parts: List[str] = []
    sources: List[Source] = []
    for i, d in enumerate(docs, start=1):
        meta = getattr(d, "metadata", {}) or {}
        src = Source(
            index=i,
            source=str(meta.get("source", "unknown")),
            page=int(meta.get("page", 0) or 0),
            text=getattr(d, "page_content", ""),
        )
        sources.append(src)
        parts.append(f"[{i}] (source: {src.source}, page: {src.page})\n{src.text}")
    return "\n\n".join(parts), sources


def _llm(settings: Settings):
    """Lazy import so tests can stub this out."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.openai_api_key,
        temperature=0.1,
        streaming=True,
    )


def answer(question: str, settings: Settings) -> RAGResult:
    """Non-streaming RAG call. Useful for eval and tests."""
    docs = retrieve(question, settings)
    context, sources = _format_context(docs)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(context=context)},
        {"role": "user", "content": question},
    ]
    response = _llm(settings).invoke(messages)
    return RAGResult(answer=response.content, sources=sources)


def stream_answer(question: str, settings: Settings) -> Iterator:
    """Yield tokens as they arrive. Returns the source list via .sources
    on the generator after exhaustion is not possible in plain generators,
    so callers should fetch sources separately via prepare_context().
    """
    docs = retrieve(question, settings)
    context, sources = _format_context(docs)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(context=context)},
        {"role": "user", "content": question},
    ]
    for chunk in _llm(settings).stream(messages):
        yield chunk.content, sources
