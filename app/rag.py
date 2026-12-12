"""Core RAG pipeline: retrieve -> refusal gate -> generate -> verified citations."""

import re
from typing import List, Optional

from . import config
from .chunking import Chunk
from .embeddings import encode
from .index import Index, build_index
from .llm import chat_json
from .schemas import AskResponse, Citation

REFUSAL_TEXT = "The policy documents do not contain information about this."

SYSTEM_PROMPT = (
    "You are a company policy assistant. Answer ONLY using the numbered sources "
    "provided by the user.\n"
    "Rules:\n"
    "- Use only facts that appear in the sources. Never use outside knowledge.\n"
    "- If the sources do not contain the answer, set \"answered\" to false.\n"
    "- Cite every source you rely on by its number.\n"
    'Return ONLY JSON in exactly this shape:\n'
    '{"answered": true|false, "answer": "<concise answer>", '
    '"used": [<source numbers you used>], '
    '"quotes": {"<source number>": "<a sentence copied verbatim from that source>"}}'
)


def _normalize(text: str) -> str:
    """Lower-case and strip markdown/extra whitespace for comparison."""
    text = re.sub(r"[*#`_>|]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def _split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def _best_quote(chunk: Chunk, model_quote: Optional[str]) -> str:
    """Return a quote that is guaranteed to appear verbatim in the source chunk.

    1. If the model's quote is already a verbatim substring, keep it.
    2. Otherwise fall back to the source sentence with the highest token overlap.
    3. Final fallback: the first sentence (or the whole chunk).
    """
    sentences = _split_sentences(chunk.text)
    if not sentences:
        return chunk.text.strip()

    if model_quote:
        if _normalize(model_quote) and _normalize(model_quote) in _normalize(chunk.text):
            return model_quote.strip()

        target_tokens = set(_normalize(model_quote).split())
        if target_tokens:
            return max(
                sentences,
                key=lambda s: len(target_tokens & set(_normalize(s).split())),
            ).strip()

    return sentences[0].strip()


class Rag:
    def __init__(self) -> None:
        self.index: Optional[Index] = None

    def load(self) -> None:
        self.index = build_index()

    def _refusal(self, question: str) -> AskResponse:
        return AskResponse(question=question, answered=False, answer=REFUSAL_TEXT, citations=[])

    def answer(self, question: str) -> AskResponse:
        if self.index is None:
            self.load()

        query_vec = encode([question])[0]
        results = self.index.search(query_vec, config.TOP_K)

        top_score = results[0][1] if results else 0.0
        if not results or top_score < config.REFUSAL_THRESHOLD:
            return self._refusal(question)

        sources = "\n\n".join(
            f"[{i}] doc_id={chunk.doc_id} section={chunk.section} heading={chunk.heading}\n{chunk.text}"
            for i, (chunk, _score) in enumerate(results, start=1)
        )
        user_prompt = f"Sources:\n\n{sources}\n\nQuestion: {question}"

        data = chat_json(SYSTEM_PROMPT, user_prompt)

        if not data.get("answered"):
            return self._refusal(question)

        used = data.get("used") or []
        quotes = data.get("quotes") or {}

        citations: List[Citation] = []
        seen = set()
        for raw_n in used:
            try:
                n = int(raw_n)
            except (TypeError, ValueError):
                continue
            if n < 1 or n > len(results):
                continue
            chunk, _score = results[n - 1]
            key = (chunk.doc_id, chunk.section)
            if key in seen:
                continue
            seen.add(key)
            model_quote = quotes.get(str(n)) or quotes.get(n)
            citations.append(
                Citation(
                    doc_id=chunk.doc_id,
                    section=chunk.section,
                    quote=_best_quote(chunk, model_quote),
                )
            )

        # Grounded check: answered, but nothing we can cite -> refuse honestly.
        if not citations:
            return self._refusal(question)

        answer_text = str(data.get("answer") or "").strip()
        if not answer_text:
            answer_text = " ".join(c.quote for c in citations)

        return AskResponse(
            question=question,
            answered=True,
            answer=answer_text,
            citations=citations,
        )
