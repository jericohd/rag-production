from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
from langchain.schema import Document
from tenacity import retry, stop_after_attempt, wait_exponential

from config import settings
from db import get_engine
from observability.logger import get_logger

logger = get_logger(__name__)


class EmbeddingPipeline:
    def __init__(self, vectorstore: PGVector | None = None):
        self.embeddings = OpenAIEmbeddings(
            model=settings.embedding_model,
            openai_api_key=settings.openai_api_key,
        )
        self.vectorstore = vectorstore or self._build_vectorstore()

    def _build_vectorstore(self) -> PGVector:
        return PGVector(
            embeddings=self.embeddings,
            collection_name=settings.collection_name,
            connection=get_engine(),
            use_jsonb=True,
        )

    @retry(
        stop=stop_after_attempt(settings.max_retries),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    )
    def ingest(self, documents: list[Document]) -> list[str]:
        if not documents:
            return []
        ids = self.vectorstore.add_documents(documents)
        logger.info("ingested_documents", count=len(documents))
        return ids
