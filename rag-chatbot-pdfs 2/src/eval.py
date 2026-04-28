"""Tiny offline evaluator.

Runs each gold question through the RAG pipeline and computes:
  * faithfulness  - does the answer stay within the retrieved context?
  * relevance     - is the answer on-topic for the question?

Faithfulness uses LLM-as-judge with a strict yes/no prompt. Relevance uses
embedding cosine similarity between question and answer.

Usage
-----
    python -m src.eval                        # uses data/golden.jsonl
    python -m src.eval data/my_golden.jsonl   # custom file

The gold file is JSONL with: {"question": "...", "expected_substring": "..."}
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List

from .config import get_settings
from .rag import answer


JUDGE_PROMPT = """You are evaluating whether an ANSWER is fully supported by
the CONTEXT used to produce it. Reply with only 'YES' or 'NO'.

CONTEXT:
{context}

ANSWER:
{answer}
"""


def _cosine(a, b):
    import numpy as np

    a = np.asarray(a, dtype="float32")
    b = np.asarray(b, dtype="float32")
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1e-9
    return float(np.dot(a, b) / denom)


def _embed(texts: List[str], settings) -> List[List[float]]:
    from langchain_openai import OpenAIEmbeddings

    emb = OpenAIEmbeddings(model=settings.embed_model, api_key=settings.openai_api_key)
    return emb.embed_documents(texts)


def _judge(answer_text: str, context_text: str, settings) -> bool:
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(model=settings.llm_model, api_key=settings.openai_api_key, temperature=0)
    messages = [
        {"role": "system", "content": "You are a strict evaluator."},
        {"role": "user", "content": JUDGE_PROMPT.format(context=context_text, answer=answer_text)},
    ]
    out = llm.invoke(messages).content.strip().upper()
    return out.startswith("YES")


def evaluate(path: str = "data/golden.jsonl") -> None:
    settings = get_settings()
    file = Path(path)
    if not file.exists():
        print(f"No gold file at {path}; skipping eval.")
        return

    rows = [json.loads(line) for line in file.read_text().splitlines() if line.strip()]
    if not rows:
        print("Gold file is empty.")
        return

    n = len(rows)
    faithful = 0
    relevances: List[float] = []

    for i, row in enumerate(rows, start=1):
        q = row["question"]
        result = answer(q, settings)
        ctx = "\n\n".join(s.text for s in result.sources)

        ok = _judge(result.answer, ctx, settings)
        faithful += int(ok)

        embs = _embed([q, result.answer], settings)
        relevances.append(_cosine(embs[0], embs[1]))

        print(f"[{i}/{n}] faithful={ok}  relevance={relevances[-1]:.3f}  q={q!r}")

    print()
    print(f"Faithfulness: {faithful}/{n} = {faithful / n:.0%}")
    print(f"Mean relevance: {sum(relevances) / n:.3f}")


if __name__ == "__main__":
    evaluate(sys.argv[1] if len(sys.argv) > 1 else "data/golden.jsonl")
