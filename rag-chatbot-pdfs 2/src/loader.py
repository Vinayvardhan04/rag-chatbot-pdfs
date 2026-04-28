"""PDF and text loading + chunking.

Design notes
------------
We split on character count (with overlap) rather than pages because pages
are arbitrary units of layout, not meaning. ~800 chars with ~120 overlap
keeps each chunk small enough to be cheap and large enough to retain
sentence-level context. Each chunk carries `source` and `page` metadata so
the UI can render citations.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

try:  # pypdf is the recommended successor to PyPDF2
    from pypdf import PdfReader
except ImportError:  # pragma: no cover - fallback for older envs
    PdfReader = None  # type: ignore[assignment]


@dataclass
class Chunk:
    text: str
    source: str  # filename or path
    page: int    # 1-indexed; 0 for non-paginated text

    def as_metadata(self) -> dict:
        return {"source": self.source, "page": self.page}


def _split_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Greedy character-level splitter with overlap.

    Why not a token-based splitter? Characters are deterministic and don't
    require a tokenizer. For PDF QA the difference is negligible, and we
    avoid a dependency.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be in [0, chunk_size)")

    text = text.strip()
    if not text:
        return []

    chunks: List[str] = []
    start = 0
    n = len(text)
    step = chunk_size - overlap
    while start < n:
        end = min(start + chunk_size, n)
        chunks.append(text[start:end])
        if end == n:
            break
        start += step
    return chunks


def load_pdf(path: str | Path, chunk_size: int, overlap: int) -> List[Chunk]:
    """Read a PDF and return chunks with page metadata."""
    if PdfReader is None:
        raise RuntimeError(
            "pypdf is not installed. Run `pip install -r requirements.txt`."
        )

    path = Path(path)
    reader = PdfReader(str(path))
    out: List[Chunk] = []
    for page_idx, page in enumerate(reader.pages, start=1):
        page_text = (page.extract_text() or "").strip()
        if not page_text:
            continue
        for piece in _split_text(page_text, chunk_size, overlap):
            out.append(Chunk(text=piece, source=path.name, page=page_idx))
    return out


def load_text(path: str | Path, chunk_size: int, overlap: int) -> List[Chunk]:
    """Load a plain-text file (used for sample.txt and tests)."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    return [
        Chunk(text=piece, source=path.name, page=0)
        for piece in _split_text(text, chunk_size, overlap)
    ]


def load_any(path: str | Path, chunk_size: int, overlap: int) -> List[Chunk]:
    """Dispatch by extension."""
    p = Path(path)
    if p.suffix.lower() == ".pdf":
        return load_pdf(p, chunk_size, overlap)
    return load_text(p, chunk_size, overlap)


def chunks_to_documents(chunks: Iterable[Chunk]):
    """Convert our Chunk dataclass to LangChain Document objects.

    Imported lazily so unit tests for the splitter don't require LangChain.
    """
    from langchain_core.documents import Document

    return [Document(page_content=c.text, metadata=c.as_metadata()) for c in chunks]
