from functools import lru_cache

from fastapi import APIRouter, Depends, HTTPException, Request
from langchain_openai import ChatOpenAI

from api.deps import (
    build_messages,
    build_sources,
    folio,
    get_cache,
    get_cost_tracker as _get_cost_tracker,
    get_identity,
    get_online_evaluator as _get_online_evaluator,
    get_retriever as _get_retriever,
    get_store,
    scrub,
)
from api.middleware.rate_limit import QUERY_LIMIT, limiter
from api.schemas import QueryRequest, QueryResponse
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
    )


# `def` y no `async def`: FastAPI la corre en un hilo y una pregunta lenta no detiene a las demás.
@router.post("/query", response_model=QueryResponse)
@limiter.shared_limit(QUERY_LIMIT, scope="preguntas")
def query_endpoint(
    request: Request,
    body: QueryRequest,
    quien: ApiKey = Depends(get_identity),
    retriever: ProductionRetriever = Depends(_get_retriever),
) -> QueryResponse:
    try:
        return _responder(body, quien.tenant, retriever)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=folio("query_failed", exc)) from None


def _responder(body: QueryRequest, tenant: str, retriever: ProductionRetriever) -> QueryResponse:
    # Desde aquí los datos personales ya no están: ni en registros, ni en trazas, ni con el proveedor.
    pregunta = scrub(body.query)

    cache = get_cache() if body.top_k is None else None
    espacio = f"{tenant}|{get_store().marker(tenant)}" if cache else ""
    if cache and (previa := cache.get(pregunta, espacio)):
        return QueryResponse(**{**previa, "cached": True, "cost_usd": 0.0})

    r = retriever.retrieve(pregunta, trace_id=body.trace_id, tenant=tenant, top_k=body.top_k)
    if r.fallback:
        return QueryResponse(
            answer=FALLBACK_ANSWER, sources=[], fallback=True,
            latency_ms=r.latency_ms, docs_pre_rerank=r.docs_pre_rerank,
        )

    respuesta = _get_llm().invoke(build_messages(pregunta, r.documents))
    contextos = [d.page_content for d in r.documents]
    fiel = _get_online_evaluator().evaluate(pregunta, respuesta.content, contextos, body.trace_id)
    uso = getattr(respuesta, "usage_metadata", None) or {}
    costo = _get_cost_tracker().calculate(
        query=pregunta, contexts=contextos, answer=respuesta.content,
        prompt_tokens=uso.get("input_tokens"), completion_tokens=uso.get("output_tokens"),
    )

    salida = QueryResponse(
        # Sin respaldo en los documentos no se entrega: se dice que no se sabe.
        answer=respuesta.content if fiel.is_faithful else FALLBACK_ANSWER,
        sources=build_sources(r.documents, r.scores),
        fallback=not fiel.is_faithful,
        latency_ms=r.latency_ms,
        docs_pre_rerank=r.docs_pre_rerank,
        cost_usd=None if costo.total_usd is None else round(costo.total_usd, 6),
        faithfulness_score=round(fiel.score, 4),
        faithfulness_warning=not fiel.is_faithful,
    )
    if cache and fiel.is_faithful:
        cache.set(pregunta, espacio, salida.model_dump())
    return salida
