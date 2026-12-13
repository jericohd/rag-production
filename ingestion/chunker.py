from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

from config import settings


class DocumentChunker:
    def __init__(self, chunk_size: int | None = None, chunk_overlap: int | None = None):
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
        )

    def chunk(self, documents: list[Document]) -> list[Document]:
        if not documents:
            return []
        return self._splitter.split_documents(documents)

    def chunk_text(self, text: str, metadata: dict | None = None) -> list[Document]:
        if not text or not text.strip():
            return []
        doc = Document(page_content=text, metadata=metadata or {})
        return self.chunk([doc])
