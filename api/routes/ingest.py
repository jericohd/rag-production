from functools import lru_cache

from fastapi import APIRouter, HTTPException

from api.schemas import IngestRequest, IngestResponse
from ingestion.chunker import DocumentChunker
from ingestion.embedder import EmbeddingPipeline

router = APIRouter()


@lru_cache(maxsize=1)
def _get_chunker() -> DocumentChunker:
    return DocumentChunker()


@lru_cache(maxsize=1)
def _get_pipeline() -> EmbeddingPipeline:
    return EmbeddingPipeline()


@router.post("/ingest", response_model=IngestResponse)
async def ingest_endpoint(request: IngestRequest) -> IngestResponse:
    chunks = _get_chunker().chunk_text(request.content, metadata=request.metadata)

    if not chunks:
        raise HTTPException(status_code=422, detail="Content produced no chunks after splitting.")

    try:
        ids = _get_pipeline().ingest(chunks)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Embedding/storage error: {exc}") from exc

    return IngestResponse(ids=ids, chunks_created=len(chunks))
