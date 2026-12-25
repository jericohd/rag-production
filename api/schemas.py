import math
import re
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, Field, field_validator

from ingestion.pii_filter import PIIFilter


def _limpio(v: str) -> str:
    """Sin nulos (Postgres no los admite) ni medios caracteres (no se pueden guardar ni mandar)."""
    try:
        v.encode()
    except UnicodeEncodeError:
        raise ValueError("el texto tiene caracteres inválidos") from None
    return v.replace("\x00", "")


Texto = Annotated[str, AfterValidator(_limpio)]


class QueryRequest(BaseModel):
    query: Texto = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=10)
    trace_id: str | None = Field(default=None, max_length=100, pattern=r"^[\w.:-]+$")


class SourceDoc(BaseModel):
    content: str
    metadata: dict
    score: float


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceDoc]
    fallback: bool
    latency_ms: float
    docs_pre_rerank: int
    cost_usd: float | None = None
    faithfulness_score: float | None = None
    faithfulness_warning: bool = False
    cached: bool = False


class IngestRequest(BaseModel):
    content: Texto = Field(..., min_length=1, max_length=200_000)
    doc_id: str | None = Field(default=None, min_length=1, max_length=200, pattern=r"^[\w.:-]+$")
    metadata: dict[str, Any] = Field(default_factory=dict, max_length=50)

    @field_validator("doc_id")
    @classmethod
    def _sin_datos_personales(cls, v: str | None) -> str | None:
        if v and PIIFilter().has_pii(v):
            raise ValueError("doc_id no debe llevar datos personales (correo, teléfono, CURP, RFC)")
        return v

    @field_validator("metadata")
    @classmethod
    def _valores_simples(cls, v: dict[str, Any]) -> dict[str, Any]:
        pii, limpia = PIIFilter(), {}
        for k, x in v.items():
            if not re.fullmatch(r"[\w-]{1,50}", k) or pii.has_pii(k):
                raise ValueError("cada nombre en metadata lleva sólo letras, números y guiones, sin datos personales")
            if isinstance(x, str):
                x = _limpio(x)
            elif not isinstance(x, (int, float, bool, type(None))) or isinstance(x, float) and not math.isfinite(x):
                raise ValueError("metadata sólo admite texto corto, números y sí/no")
            if len(str(x)) > 1000:
                raise ValueError("un valor de metadata es demasiado largo")
            limpia[k] = pii.scrub(str(x)).redacted_text if not isinstance(x, bool) and pii.has_pii(str(x)) else x
        return limpia


class IngestResponse(BaseModel):
    doc_id: str
    ids: list[str]
    chunks_created: int


class DeleteResponse(BaseModel):
    doc_id: str
    chunks_deleted: int


class HealthResponse(BaseModel):
    status: str
    checks: dict[str, bool]
