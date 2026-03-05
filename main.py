"""
Dataskilled CLI - Self-learning data agent.

Usage:
    uv run python main.py "Who won the most championships?"
    uv run python main.py  # Interactive mode

    # Use Mistral AI (set MISTRAL_API_KEY and LLM_PROVIDER=mistral)
    LLM_PROVIDER=mistral uv run python main.py "Your question"
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

from dataskilled.agent import create_data_agent, run_agent
from dataskilled.knowledge.base import KnowledgeBase
from dataskilled.learnings.store import LearningsStore
from dataskilled.paths import PROJECT_ROOT

DB_PATH = PROJECT_ROOT / "data" / "sample.db"
DB_URL = f"sqlite:///{DB_PATH}"


def main():
    provider = os.getenv("LLM_PROVIDER", "openai").lower()
    if provider not in ("openai", "mistral"):
        print("Error: LLM_PROVIDER must be 'openai' or 'mistral'.")
        sys.exit(1)

    if provider == "mistral" and not os.getenv("MISTRAL_API_KEY"):
        print("Error: MISTRAL_API_KEY is required when LLM_PROVIDER=mistral.")
        sys.exit(1)
    if provider == "openai" and not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY is required when LLM_PROVIDER=openai.")
        sys.exit(1)

    if not DB_PATH.exists():
        from dataskilled.scripts.load_data import create_sample_db

        create_sample_db()

    kb = None
    if (PROJECT_ROOT / ".chroma_db").exists():
        kb = KnowledgeBase(persist_directory=".chroma_db", embedding_provider=provider)
    learnings = LearningsStore(
        persist_directory=".chroma_learnings", embedding_provider=provider
    )

    agent = create_data_agent(
        db_url=DB_URL,
        knowledge_base=kb,
        learnings_store=learnings,
        provider=provider,
    )

    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        print(f"Q: {question}\n")
        answer = run_agent(agent, question)
        print(f"A: {answer}")
    else:
        print("Dataskilled - Self-learning data agent (Ctrl+C to exit)\n")
        while True:
            try:
                question = input("You: ").strip()
                if not question:
                    continue
                answer = run_agent(agent, question)
                print(f"\nAgent: {answer}\n")
            except KeyboardInterrupt:
                print("\nBye!")
                break


if __name__ == "__main__":
    main()
