"""
Load knowledge from txt files into the vector store.

Usage:
    uv run python -m dataskilled.scripts.load_knowledge
    uv run python -m dataskilled.scripts.load_knowledge --path ./my_docs
    uv run python -m dataskilled.scripts.load_knowledge --recreate
    uv run python -m dataskilled.scripts.load_knowledge --provider mistral  # Use Mistral embeddings
"""

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")

from dataskilled.knowledge.base import KnowledgeBase
from dataskilled.paths import KNOWLEDGE_DIR, PROJECT_ROOT

load_dotenv(PROJECT_ROOT / ".env")


def main():
    parser = argparse.ArgumentParser(description="Load knowledge from txt files")
    parser.add_argument(
        "--path",
        type=str,
        default=str(KNOWLEDGE_DIR),
        help="Directory containing .txt files",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Clear existing knowledge and reload",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="openai",
        choices=["openai", "mistral"],
        help="Embedding provider (must match LLM_PROVIDER when querying)",
    )
    args = parser.parse_args()

    if args.provider == "mistral" and not os.getenv("MISTRAL_API_KEY"):
        print("Error: MISTRAL_API_KEY required when --provider=mistral")
        return 1
    if args.provider == "openai" and not os.getenv("OPENAI_API_KEY"):
        print("Warning: OPENAI_API_KEY not set. Embeddings will fail.")

    kb = KnowledgeBase(persist_directory=".chroma_db", embedding_provider=args.provider)

    if args.recreate:
        print("Recreating knowledge base...")
        kb.clear()
        kb = KnowledgeBase(persist_directory=".chroma_db", embedding_provider=args.provider)

    path = Path(args.path)
    if not path.exists():
        print(f"Path not found: {path}")
        return 1

    count = kb.load_txt_files(path)
    print(f"Loaded {count} chunks from {path}")
    return 0


if __name__ == "__main__":
    exit(main())
