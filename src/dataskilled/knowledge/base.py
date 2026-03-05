"""Knowledge base backed by Chroma vector store for txt files."""

from pathlib import Path
from typing import Optional

from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


class KnowledgeBase:
    """Vector store for knowledge from txt files. Supports similarity search."""

    def __init__(
        self,
        persist_directory: str | Path = ".chroma_db",
        collection_name: str = "dataskilled_knowledge",
        embedding_model: str = "text-embedding-3-small",
    ):
        self.persist_directory = Path(persist_directory)
        self.collection_name = collection_name
        self.embeddings = OpenAIEmbeddings(model=embedding_model)
        self._vector_store: Optional[Chroma] = None

    @property
    def vector_store(self) -> Chroma:
        """Lazy-load vector store."""
        if self._vector_store is None:
            self._vector_store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=str(self.persist_directory),
            )
        return self._vector_store

    def load_txt_files(self, directory: str | Path) -> int:
        """Load all .txt files from a directory into the knowledge base.

        Args:
            directory: Path to directory containing txt files.

        Returns:
            Number of documents loaded.
        """
        dir_path = Path(directory)
        if not dir_path.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")

        loader = DirectoryLoader(
            str(dir_path),
            glob="**/*.txt",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
        )
        documents = loader.load()

        if not documents:
            return 0

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
        splits = text_splitter.split_documents(documents)

        self.vector_store.add_documents(splits)
        return len(splits)

    def add_text(self, name: str, content: str) -> None:
        """Add a single text document to the knowledge base."""
        from langchain_core.documents import Document

        doc = Document(page_content=content, metadata={"name": name})
        self.vector_store.add_documents([doc])

    def search(self, query: str, k: int = 4) -> list[str]:
        """Search the knowledge base for relevant context.

        Args:
            query: Natural language query.
            k: Number of chunks to return.

        Returns:
            List of relevant text chunks.
        """
        docs = self.vector_store.similarity_search(query, k=k)
        return [d.page_content for d in docs]

    def clear(self) -> None:
        """Clear the knowledge base (for recreate)."""
        self._vector_store = None
        import shutil

        if self.persist_directory.exists():
            shutil.rmtree(self.persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
