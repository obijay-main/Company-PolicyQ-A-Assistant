"""Environment-driven configuration with sane defaults.

Every value is overridable via environment variables (see .env.example).
No secrets live in the repository.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent


def _resolve_docs_dir(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (BASE_DIR / p)


PORT = int(os.getenv("PORT", "8000"))
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")
EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
TOP_K = int(os.getenv("TOP_K", "6"))
REFUSAL_THRESHOLD = float(os.getenv("REFUSAL_THRESHOLD", "0.35"))
DOCS_DIR = _resolve_docs_dir(os.getenv("DOCS_DIR", "policies"))
REQUEST_TIMEOUT_S = float(os.getenv("REQUEST_TIMEOUT_S", "55"))
