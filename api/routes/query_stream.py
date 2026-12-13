"""SSE streaming endpoint — /v1/query/stream.

Tokens are yielded as they arrive from the LLM.  After all tokens have been
streamed, a final JSON event delivers sources, latency, and ``done: true``.

Event wire format (each message)::

    data: <token_text>\n\n          # one per LLM output token
    data: {"done": true, ...}\n\n   # final metadata event

Fallback (no documents found)::

    data: {"fallback": true, "message": "..."}\n\n
"""

from __future__ import annotations

import json
import time
from functools import lru_cache
from typing import AsyncGenerator

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage

from api.schemas import QueryRequest, SourceDoc
from config import settings
from observability.logger import get_logger
from retrieval.retriever import FALLBACK_ANSWER, ProductionRetriever

logger = get_logger(__name__)

router = APIRouter()

_MAX_SOURCE_CONTENT_LEN = 500


@lru_cache(maxsize=1)
def _get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.llm_model,
        openai_api_key=settings.openai_api_key,
        timeout=settings.llm_timeout,
        max_retries=settings.max_retries,
        streaming=True,
    )


# ---------------------------------------------------------------------------
# SSE generator
# ---------------------------------------------------------------------------

async def _event_stream(
    request: QueryRequest,
    retriever: ProductionRetriever,
) -> AsyncGenerator[str, None]:
    """Async generator that yields raw SSE-formatted strings."""
    t0 = time.perf_counter()

    # 1. Retrieve documents (synchronous, runs in the event loop via FastAPI)
    result = retriever.retrieve(request.query, trace_id=request.trace_id)

    # 2. Fallback path — emit a single structured event and finish
    if result.fallback:
        payload = json.dumps({"fallback": True, "message": FALLBACK_ANSWER})
        yield f"data: {payload}\n\n"
        return

    # 3. Build LLM prompt (same as non-streaming endpoint)
    context = "\n\n".join(doc.page_content for doc in result.documents)
    messages = [
        SystemMessage(
            content=(
                "You are a helpful assistant. Answer the user's question using "
                "ONLY the provided context. If the context does not contain enough "
                "information, say so explicitly."
            )
        ),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {request.query}"),
    ]

    # 4. Stream tokens
    llm = _get_llm()
    async for chunk in llm.astream(messages):
        token: str = chunk.content  # type: ignore[union-attr]
        if token:
            yield f"data: {token}\n\n"

    # 5. Final metadata event
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    sources = [
        SourceDoc(
            content=doc.page_content[:_MAX_SOURCE_CONTENT_LEN],
            metadata=doc.metadata,
            score=round(score, 4),
        ).model_dump()
        for doc, score in zip(result.documents, result.scores)
    ]
    final = json.dumps(
        {
            "done": True,
            "sources": sources,
            "latency_ms": latency_ms,
            "docs_pre_rerank": result.docs_pre_rerank,
        }
    )
    yield f"data: {final}\n\n"

    logger.info(
        "stream_complete",
        query=request.query,
        latency_ms=latency_ms,
        sources=len(sources),
    )


# ---------------------------------------------------------------------------
# Route
# ---------------------------------------------------------------------------

# Dependency: se inyecta al arrancar con app.dependency_overrides.
# Va antes de la ruta: Depends() evalúa el nombre al definir la función.
def _get_retriever() -> ProductionRetriever:  # pragma: no cover
    raise NotImplementedError("Retriever must be injected via app.dependency_overrides")


@router.post("/query/stream")
async def query_stream_endpoint(
    request: QueryRequest,
    retriever: ProductionRetriever = Depends(_get_retriever),
) -> StreamingResponse:
    """Stream LLM tokens as SSE events, then emit a final metadata event."""
    return StreamingResponse(
        _event_stream(request, retriever),
        media_type="text/event-stream",
        headers={
            # Prevent proxies from buffering the stream
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
