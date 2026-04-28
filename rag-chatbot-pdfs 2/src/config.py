"""Centralized configuration loaded from environment variables.

Putting every tunable in one place makes it easy to swap models, adjust
chunking, or move from local Chroma to a managed vector DB without hunting
through the codebase.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    openai_api_key: str
    embed_model: str
    llm_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    persist_dir: str


def get_settings() -> Settings:
    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        embed_model=os.getenv("EMBED_MODEL", "text-embedding-3-small"),
        llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
        chunk_size=_int("CHUNK_SIZE", 800),
        chunk_overlap=_int("CHUNK_OVERLAP", 120),
        top_k=_int("TOP_K", 4),
        persist_dir=os.getenv("PERSIST_DIR", ".chroma"),
    )
