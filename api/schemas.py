from typing import Any

from pydantic import BaseModel, Field, field_validator


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    trace_id: str | None = None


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
    content: str = Field(..., min_length=1, max_length=200_000)
    doc_id: str | None = Field(default=None, min_length=1, max_length=200, pattern=r"^[\w.:-]+$")
    metadata: dict[str, Any] = Field(default_factory=dict, max_length=50)

    @field_validator("content")
    @classmethod
    def _sin_nulos(cls, v: str) -> str:
        return v.replace("\x00", "")  # Postgres no admite el carácter nulo

    @field_validator("metadata")
    @classmethod
    def _valores_simples(cls, v: dict[str, Any]) -> dict[str, Any]:
        for k, x in v.items():
            if len(k) > 100 or not isinstance(x, (str, int, float, bool, type(None))) or len(str(x)) > 1000:
                raise ValueError("metadata sólo admite texto corto, números y sí/no")
        return v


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
