"""Unit tests for the chunking logic.

These tests intentionally avoid OpenAI / Chroma so they run instantly in CI
without any credentials.
"""

from pathlib import Path

import pytest

from src.loader import _split_text, load_text


def test_split_text_empty_returns_empty():
    assert _split_text("", 100, 10) == []


def test_split_text_short_input_one_chunk():
    out = _split_text("hello world", 100, 10)
    assert out == ["hello world"]


def test_split_text_overlap_is_applied():
    text = "abcdefghij" * 5  # 50 chars
    out = _split_text(text, chunk_size=20, overlap=5)
    assert all(len(c) <= 20 for c in out)
    # consecutive chunks share their overlap
    for prev, nxt in zip(out, out[1:]):
        assert prev[-5:] == nxt[:5]


def test_split_text_rejects_bad_overlap():
    with pytest.raises(ValueError):
        _split_text("abc", chunk_size=10, overlap=10)


def test_load_text_returns_chunks_with_metadata(tmp_path: Path):
    p = tmp_path / "doc.txt"
    p.write_text("alpha beta gamma delta " * 80)
    chunks = load_text(p, chunk_size=200, overlap=20)
    assert len(chunks) > 1
    assert all(c.source == "doc.txt" for c in chunks)
    assert all(c.page == 0 for c in chunks)
    assert all(c.text for c in chunks)
