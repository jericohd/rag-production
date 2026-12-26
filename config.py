from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ApiKey(BaseModel):
    """Quién es el dueño de una llave: su empresa aísla los datos; `ingest` permite subir y borrar."""

    user: str = Field(min_length=1)
    tenant: str = Field(min_length=1)
    ingest: bool = False


class Settings(BaseSettings):
    # hide_input: un error de configuración no debe imprimir llaves en el registro.
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", hide_input_in_errors=True, extra="ignore")  # .env también lleva variables de Docker

    # Acceso. JSON: {"<llave de 24+ letras>": {"user": "ana", "tenant": "acme", "ingest": true}}
    # Sin llaves configuradas nadie entra.
    api_keys: dict[str, ApiKey] = Field(default_factory=dict)

    @field_validator("api_keys")
    @classmethod
    def _llaves_largas(cls, v: dict[str, ApiKey]) -> dict[str, ApiKey]:
        if any(len(k) < 24 for k in v):
            raise ValueError("cada llave de API_KEYS necesita al menos 24 caracteres")
        return v

    # OpenAI
    openai_api_key: str
    embedding_model: str = "text-embedding-3-small"

    # PostgreSQL / pgvector
    postgres_url: str
    collection_name: str = "rag_documents"

    # Chunking
    chunk_size: int = 512
    chunk_overlap: int = 64

    # Retrieval
    top_k: int = 10
    top_k_rerank: int = 3
    dense_weight: float = 0.7
    bm25_weight: float = 0.3

    # Reranker
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # Debajo de este puntaje del reranker un documento no cuenta como relevante. Se mide con evals/run_eval.py.
    min_rerank_score: float = 0.0

    # LLM
    llm_model: str = "gpt-4o-mini"
    llm_timeout: int = 30
    max_retries: int = 1
    # USD por millón de tokens de modelos que no están en cost_tracker.py: {"modelo": {"input": 1, "output": 2}}
    llm_prices: dict[str, dict[str, float]] = Field(default_factory=dict)

    # Langfuse observability
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    # Caché de respuestas (Redis). Vacío = apagado; también guarda ahí los contadores del límite de uso.
    redis_url: str = ""
    cache_ttl_seconds: int = 3600

    # Hallucination detection. Multilingüe: el anterior sólo entendía inglés y rechazaba respuestas correctas en español.
    nli_model: str = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
    faithfulness_threshold: float = 0.9


settings = Settings()
