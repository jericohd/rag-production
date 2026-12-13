from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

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

    # LLM
    llm_model: str = "gpt-4o-mini"
    llm_timeout: int = 30
    max_retries: int = 3

    # Langfuse observability
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    # Semantic cache (Redis)
    redis_url: str = "redis://localhost:6379"
    cache_similarity_threshold: float = 0.95
    cache_ttl_seconds: int = 3600

    # Hallucination detection
    nli_model: str = "cross-encoder/nli-deberta-v3-small"
    faithfulness_threshold: float = 0.5

    # Multi-query retrieval
    multi_query_n: int = 3


settings = Settings()
