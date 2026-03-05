"""
Dataskilled CLI - Self-learning data agent.

Usage:
    uv run python main.py "Who won the most championships?"
    uv run python main.py  # Interactive mode
"""

import os
import sys
from pathlib import Path

from dataskilled.agent import create_data_agent, run_agent
from dataskilled.knowledge.base import KnowledgeBase
from dataskilled.learnings.store import LearningsStore
from dataskilled.paths import PROJECT_ROOT

DB_PATH = PROJECT_ROOT / "data" / "sample.db"
DB_URL = f"sqlite:///{DB_PATH}"


def main():
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY environment variable is required.")
        sys.exit(1)

    if not DB_PATH.exists():
        print("Database not found. Run: uv run python -m dataskilled.scripts.load_data")
        sys.exit(1)

    kb = None
    if (PROJECT_ROOT / ".chroma_db").exists():
        kb = KnowledgeBase(persist_directory=".chroma_db")
    learnings = LearningsStore(persist_directory=".chroma_learnings")

    agent = create_data_agent(
        db_url=DB_URL,
        knowledge_base=kb,
        learnings_store=learnings,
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
