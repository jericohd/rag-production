import hashlib

from fastapi import APIRouter, Depends, HTTPException, Request

from api.deps import folio, get_store, get_writer, scrub
from api.middleware.rate_limit import INGEST_LIMIT, limiter
from api.schemas import DeleteResponse, IngestRequest, IngestResponse
from config import ApiKey
from ingestion.document_store import DocumentStore

router = APIRouter()


# `def` y no `async def`: FastAPI la corre en un hilo y una carga lenta no detiene a las demás.
@router.post("/ingest", response_model=IngestResponse)
@limiter.limit(INGEST_LIMIT)
def ingest_endpoint(
    request: Request,
    body: IngestRequest,
    quien: ApiKey = Depends(get_writer),
    store: DocumentStore = Depends(get_store),
) -> IngestResponse:
    contenido = scrub(body.content)
    # Sin doc_id se usa la huella del texto: subir dos veces lo mismo no lo duplica.
    doc_id = body.doc_id or hashlib.sha256(contenido.encode()).hexdigest()[:32]
    meta = {k: scrub(v) if isinstance(v, str) else v for k, v in body.metadata.items()}
    try:
        ids = store.upsert(quien.tenant, doc_id, contenido, meta)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=folio("ingest_failed", exc)) from None
    if not ids:
        raise HTTPException(status_code=422, detail="El documento no tiene texto que indexar.")
    return IngestResponse(doc_id=doc_id, ids=ids, chunks_created=len(ids))


@router.delete("/documents/{doc_id}", response_model=DeleteResponse)
@limiter.limit(INGEST_LIMIT)
def delete_endpoint(
    request: Request,
    doc_id: str,
    quien: ApiKey = Depends(get_writer),
    store: DocumentStore = Depends(get_store),
) -> DeleteResponse:
    try:
        n = store.delete(quien.tenant, doc_id)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=folio("delete_failed", exc)) from None
    if not n:
        raise HTTPException(status_code=404, detail="No existe ese documento.")
    return DeleteResponse(doc_id=doc_id, chunks_deleted=n)
