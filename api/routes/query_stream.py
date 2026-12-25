"""Respuesta en vivo (SSE) en /v1/query/stream. Cada evento es un JSON completo:

    data: {"token": "texto"}                        uno por trozo
    data: {"done": true, "answer_ok": true, ...}    cierre normal
    data: {"fallback": true, "message": "..."}      no hay información suficiente
    data: {"error": "Error interno. Folio ..."}     falla a medio camino

El respaldo sólo se puede revisar con la respuesta completa. Si `answer_ok` es false, el cliente
debe reemplazar lo mostrado por `message`. Si no puede hacerlo, que use /v1/query.
"""

import json
import time
from functools import lru_cache
from typing import AsyncGenerator

from fastapi import APIRouter, Depends, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from langchain_openai import ChatOpenAI

from api.deps import (
    build_messages,
    build_sources,
    folio,
    get_cost_tracker,
    get_identity,
    get_online_evaluator as _get_online_evaluator,
    get_retriever as _get_retriever,
    scrub,
)
from api.middleware.rate_limit import QUERY_LIMIT, limiter
from api.schemas import QueryRequest
from config import ApiKey, settings
from retrieval.retriever import FALLBACK_ANSWER, ProductionRetriever

router = APIRouter()


@lru_cache(maxsize=1)
def _get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.llm_model,
        openai_api_key=settings.openai_api_key,
        timeout=settings.llm_timeout,
        max_retries=settings.max_retries,
        streaming=True,
        stream_usage=True,
    )


def _evento(datos: dict) -> str:
    return f"data: {json.dumps(datos, ensure_ascii=False)}\n\n"


async def _event_stream(
    body: QueryRequest, retriever: ProductionRetriever, tenant: str
) -> AsyncGenerator[str, None]:
    t0 = time.perf_counter()
    try:
        pregunta = scrub(body.query)
        r = await run_in_threadpool(
            retriever.retrieve, pregunta, trace_id=body.trace_id, tenant=tenant, top_k=body.top_k
        )
        if r.fallback:
            yield _evento({"fallback": True, "message": FALLBACK_ANSWER})
            return

        partes, uso = [], {}
        async for trozo in _get_llm().astream(build_messages(pregunta, r.documents)):
            uso = getattr(trozo, "usage_metadata", None) or uso
            if trozo.content:
                partes.append(trozo.content)
                yield _evento({"token": trozo.content})

        respuesta = "".join(partes)
        contextos = [d.page_content for d in r.documents]
        fiel = await run_in_threadpool(
            _get_online_evaluator().evaluate, pregunta, respuesta, contextos, body.trace_id
        )
        costo = get_cost_tracker().calculate(
            query=pregunta, contexts=contextos, answer=respuesta,
            prompt_tokens=uso.get("input_tokens"), completion_tokens=uso.get("output_tokens"),
        )
        yield _evento({
            "done": True,
            "answer_ok": fiel.is_faithful,
            "message": None if fiel.is_faithful else FALLBACK_ANSWER,
            "faithfulness_score": round(fiel.score, 4),
            "cost_usd": None if costo.total_usd is None else round(costo.total_usd, 6),
            "sources": [s.model_dump() for s in build_sources(r.documents, r.scores)],
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "docs_pre_rerank": r.docs_pre_rerank,
        })
    except Exception as exc:  # noqa: BLE001 — ya se mandó el 200: el error viaja como evento
        yield _evento({"error": folio("stream_failed", exc)})


@router.post("/query/stream")
@limiter.shared_limit(QUERY_LIMIT, scope="preguntas")
def query_stream_endpoint(
    request: Request,
    body: QueryRequest,
    quien: ApiKey = Depends(get_identity),
    retriever: ProductionRetriever = Depends(_get_retriever),
) -> StreamingResponse:
    return StreamingResponse(
        _event_stream(body, retriever, quien.tenant),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
