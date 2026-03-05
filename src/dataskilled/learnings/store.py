"""Learnings store - persists error patterns and fixes for self-learning."""

from pathlib import Path
from typing import Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document

from dataskilled.knowledge.base import _get_embeddings


class LearningsStore:
    """Vector store for discovered learnings (error patterns, gotchas, fixes)."""

    def __init__(
        self,
        persist_directory: str | Path = ".chroma_learnings",
        collection_name: str = "dataskilled_learnings",
        embedding_model: str | None = None,
        embedding_provider: str = "openai",
    ):
        self.persist_directory = Path(persist_directory)
        self.collection_name = collection_name
        default_model = "mistral-embed" if embedding_provider == "mistral" else "text-embedding-3-small"
        self.embeddings = _get_embeddings(embedding_provider, embedding_model or default_model)
        self._vector_store: Optional[Chroma] = None

    @property
    def vector_store(self) -> Chroma:
        if self._vector_store is None:
            self._vector_store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=str(self.persist_directory),
            )
        return self._vector_store

    def save_learning(self, title: str, learning: str) -> str:
        """Save a discovered learning (e.g., after fixing an error)."""
        content = f"Title: {title}\nLearning: {learning}"
        doc = Document(page_content=content, metadata={"title": title})
        self.vector_store.add_documents([doc])
        return f"Saved learning: {title}"

    def search_learnings(self, query: str, k: int = 3) -> list[str]:
        """Search for relevant learnings."""
        docs = self.vector_store.similarity_search(query, k=k)
        return [d.page_content for d in docs]
