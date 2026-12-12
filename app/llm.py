"""Ollama client: readiness check, warm-up, and constrained JSON chat."""

import json
import re
from typing import Dict, Optional

from . import config


class LLMError(RuntimeError):
    """Raised for any unrecoverable generation/ connectivity problem."""


_client = None


def _get_client():
    global _client
    if _client is None:
        import ollama

        _client = ollama.Client(host=config.OLLAMA_HOST)
    return _client


def _field(obj, name):
    """Read `name` from a dict or an attribute object (handles both ollama client shapes)."""
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def ensure_ready() -> list:
    """Confirm Ollama is reachable and the configured model is installed.

    Raises LLMError with an actionable message otherwise.
    """
    try:
        listing = _get_client().list()
    except Exception as exc:  # connection refused, timeout, etc.
        raise LLMError(
            f"Cannot reach Ollama at {config.OLLAMA_HOST}. "
            f"Start it (run `ollama serve`) or install it from https://ollama.com. "
            f"Details: {exc}"
        )

    names = []
    for model in (_field(listing, "models") or []):
        name = _field(model, "model") or _field(model, "name")
        if name:
            names.append(name)

    if config.OLLAMA_MODEL not in names:
        raise LLMError(
            f"Ollama model '{config.OLLAMA_MODEL}' is not installed. "
            f"Run: ollama pull {config.OLLAMA_MODEL}"
        )
    return names


def warmup() -> None:
    """One tiny generation so the model is resident in memory before real traffic."""
    try:
        _get_client().chat(
            model=config.OLLAMA_MODEL,
            messages=[{"role": "user", "content": "Reply with the single word: ready"}],
            options={"temperature": 0, "num_predict": 4},
        )
    except Exception as exc:
        raise LLMError(f"Ollama warm-up failed for model '{config.OLLAMA_MODEL}': {exc}")


def _extract_json_object(text: str) -> Optional[dict]:
    try:
        return json.loads(text)
    except Exception:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        snippet = text[start : end + 1]
        try:
            return json.loads(snippet)
        except Exception:
            return None
    return None


def chat_json(system: str, user: str) -> Dict:
    """Call the model constrained to JSON output at temperature 0. Returns a dict."""
    try:
        response = _get_client().chat(
            model=config.OLLAMA_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            format="json",
            options={"temperature": 0},
        )
    except Exception as exc:
        raise LLMError(f"Ollama chat request failed: {exc}")

    content = _field(_field(response, "message"), "content")
    if content is None:
        content = _field(response, "response")
    if not content:
        raise LLMError("Ollama returned an empty response")

    data = _extract_json_object(content)
    if data is None:
        preview = re.sub(r"\s+", " ", content)[:200]
        raise LLMError(f"Model did not return valid JSON: {preview}")
    return data
