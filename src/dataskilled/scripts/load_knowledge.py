"""
Load knowledge from txt files into the vector store.

Usage:
    uv run python -m dataskilled.scripts.load_knowledge
    uv run python -m dataskilled.scripts.load_knowledge --path ./my_docs
    uv run python -m dataskilled.scripts.load_knowledge --recreate
"""

import argparse
import os
from pathlib import Path

from dataskilled.knowledge.base import KnowledgeBase
from dataskilled.paths import KNOWLEDGE_DIR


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
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        print("Warning: OPENAI_API_KEY not set. Embeddings will fail.")

    kb = KnowledgeBase(persist_directory=".chroma_db")

    if args.recreate:
        print("Recreating knowledge base...")
        kb.clear()
        kb = KnowledgeBase(persist_directory=".chroma_db")

    path = Path(args.path)
    if not path.exists():
        print(f"Path not found: {path}")
        return 1

    count = kb.load_txt_files(path)
    print(f"Loaded {count} chunks from {path}")
    return 0


if __name__ == "__main__":
    exit(main())
