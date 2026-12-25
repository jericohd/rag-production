from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
from sqlalchemy import text

from config import settings
from db import get_engine


class EmbeddingPipeline:
    """Embeddings y tabla de pgvector. Crear una instancia prepara las tablas."""

    def __init__(self) -> None:
        self.embeddings = OpenAIEmbeddings(
            model=settings.embedding_model,
            openai_api_key=settings.openai_api_key,
            timeout=10,
            max_retries=settings.max_retries,
        )
        with get_engine().begin() as c:
            # Varios procesos arrancando con la base vacía chocarían al crear las tablas.
            c.execute(text("SELECT pg_advisory_xact_lock(7263001)"))
            self.vectorstore = PGVector(
                embeddings=self.embeddings,
                collection_name=settings.collection_name,
                connection=get_engine(),
                use_jsonb=True,
            )
