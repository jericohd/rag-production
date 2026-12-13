from functools import lru_cache

from fastapi import APIRouter, Depends, HTTPException
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage

from api.schemas import QueryRequest, QueryResponse, SourceDoc
from config import settings
from evals.hallucination_detector import HallucinationDetector
from evals.online_evaluator import OnlineEvaluator
from observability.cost_tracker import CostTracker
from observability.langfuse_client import get_langfuse_client, observe
from retrieval.retriever import FALLBACK_ANSWER, ProductionRetriever

router = APIRouter()

_MAX_SOURCE_CONTENT_LEN = 500


@lru_cache(maxsize=1)
def _get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.llm_model,
        openai_api_key=settings.openai_api_key,
        timeout=settings.llm_timeout,
        max_retries=settings.max_retries,
    )


@lru_cache(maxsize=1)
def _get_cost_tracker() -> CostTracker:
    return CostTracker()


@lru_cache(maxsize=1)
def _get_online_evaluator() -> OnlineEvaluator:
    detector = HallucinationDetector(
        model=settings.nli_model,
        threshold=settings.faithfulness_threshold,
    )
    return OnlineEvaluator(detector=detector)


# Dependency: se inyecta al arrancar con app.dependency_overrides.
# Va antes de la ruta: Depends() evalúa el nombre al definir la función.
def _get_retriever() -> ProductionRetriever:  # pragma: no cover
    raise NotImplementedError("Retriever must be injected via app.dependency_overrides")


@router.post("/query", response_model=QueryResponse)
async def query_endpoint(
    request: QueryRequest,
    retriever: ProductionRetriever = Depends(_get_retriever),
) -> QueryResponse:
    result = retriever.retrieve(request.query, trace_id=request.trace_id)

    if result.fallback:
        return QueryResponse(
            answer=FALLBACK_ANSWER,
            sources=[],
            fallback=True,
            latency_ms=result.latency_ms,
            docs_pre_rerank=0,
        )

    context = "\n\n".join(doc.page_content for doc in result.documents)

    try:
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
        response = _get_llm().invoke(messages)
        answer = response.content
        completion_tokens = getattr(response, "usage_metadata", {}).get("output_tokens")
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM error: {exc}") from exc

    contexts = [doc.page_content for doc in result.documents]

    # Cost tracking (synchronous, cheap — pure token counting)
    cost = _get_cost_tracker().calculate(
        query=request.query,
        contexts=contexts,
        answer=answer,
        completion_tokens=completion_tokens,
    )

    # Hallucination check fires async in background — non-blocking
    _get_online_evaluator().evaluate_async(
        query=request.query,
        answer=answer,
        contexts=contexts,
        trace_id=request.trace_id,
    )

    # Synchronous faithfulness check for the response flag
    faithfulness = _get_online_evaluator().evaluate_sync(
        query=request.query,
        answer=answer,
        contexts=contexts,
    )

    sources = [
        SourceDoc(
            content=doc.page_content[:_MAX_SOURCE_CONTENT_LEN],
            metadata=doc.metadata,
            score=round(score, 4),
        )
        for doc, score in zip(result.documents, result.scores)
    ]

    return QueryResponse(
        answer=answer,
        sources=sources,
        fallback=False,
        latency_ms=result.latency_ms,
        docs_pre_rerank=result.docs_pre_rerank,
        cost_usd=round(cost.total_usd, 6),
        faithfulness_score=round(faithfulness.score, 4),
        faithfulness_warning=not faithfulness.is_faithful,
    )
