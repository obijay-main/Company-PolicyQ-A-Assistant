"""FastAPI app: GET /health and POST /ask (see API_CONTRACT.md)."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .llm import LLMError, ensure_ready, warmup
from .rag import Rag
from .schemas import AskRequest, AskResponse

logger = logging.getLogger("policy-qa")

rag = Rag()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Load the index, then fail loudly if generation isn't available.
    rag.load()
    ensure_ready()
    warmup()
    yield


app = FastAPI(title="Company Policy Q&A Assistant", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    return rag.answer(request.question)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_request: Request, _exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={"error": "Invalid request: 'question' must be a string of 1-1000 characters."},
    )


@app.exception_handler(LLMError)
async def llm_error_handler(_request: Request, exc: LLMError):
    logger.error("Generation error: %s", exc)
    return JSONResponse(status_code=500, content={"error": str(exc)})


@app.exception_handler(Exception)
async def generic_error_handler(_request: Request, exc: Exception):
    logger.exception("Unhandled error")
    return JSONResponse(status_code=500, content={"error": "Internal server error."})
