from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)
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


class IngestRequest(BaseModel):
    content: str = Field(..., min_length=1)
    metadata: dict = Field(default_factory=dict)


class IngestResponse(BaseModel):
    ids: list[str]
    chunks_created: int


class HealthResponse(BaseModel):
    status: str = "ok"
