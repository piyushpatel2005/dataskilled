"""
Dataskilled CLI - Self-learning data agent.

Usage:
    uv run python main.py "Who won the most championships?"
    uv run python main.py  # Interactive mode
    uv run python main.py --llm-provider mistral --model-name mistral-small-latest "Your question"

Environment variables (overridden by CLI):
    LLM_PROVIDER, LLM_MODEL_NAME, OPENAI_API_KEY, MISTRAL_API_KEY
"""

import os
import sys
from pathlib import Path

import click
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

from dataskilled.agent import create_data_agent, run_agent
from dataskilled.knowledge.base import KnowledgeBase
from dataskilled.learnings.store import LearningsStore
from dataskilled.paths import PROJECT_ROOT

DB_PATH = PROJECT_ROOT / "data" / "sample.db"
DB_URL = f"sqlite:///{DB_PATH}"


@click.command()
@click.option(
    "--llm-provider",
    default="openai",
    envvar="LLM_PROVIDER",
    type=click.Choice(["openai", "mistral"], case_sensitive=False),
    help="LLM provider (openai or mistral).",
)
@click.option(
    "--model-name",
    default=None,
    envvar="LLM_MODEL_NAME",
    help="Model name (e.g., gpt-4o-mini, mistral-small-latest). Defaults to provider default.",
)
@click.argument("question", required=False)
def main(llm_provider: str, model_name: str | None, question: str | None) -> None:
    """Self-learning data agent. Ask a question or run in interactive mode."""
    provider = llm_provider.lower()

    if provider == "mistral" and not os.getenv("MISTRAL_API_KEY"):
        click.echo("Error: MISTRAL_API_KEY is required when using Mistral.", err=True)
        sys.exit(1)
    if provider == "openai" and not os.getenv("OPENAI_API_KEY"):
        click.echo("Error: OPENAI_API_KEY is required when using OpenAI.", err=True)
        sys.exit(1)

    if not DB_PATH.exists():
        from dataskilled.scripts.load_data import create_sample_db

        create_sample_db()

    # Embeddings always use OpenAI (works with any LLM; avoids Mistral 401 on embeddings API)
    embedding_provider = "openai"
    has_openai_key = bool(os.getenv("OPENAI_API_KEY"))

    kb = None
    if (PROJECT_ROOT / ".chroma_db").exists() and has_openai_key:
        kb = KnowledgeBase(persist_directory=".chroma_db", embedding_provider=embedding_provider)
    learnings = (
        LearningsStore(
            persist_directory=".chroma_learnings", embedding_provider=embedding_provider
        )
        if has_openai_key
        else None
    )

    agent = create_data_agent(
        db_url=DB_URL,
        knowledge_base=kb,
        learnings_store=learnings,
        provider=provider,
        model_name=model_name,
    )

    if question:
        click.echo(f"Q: {question}\n")
        answer = run_agent(agent, question)
        click.echo(f"A: {answer}")
    else:
        click.echo("Dataskilled - Self-learning data agent (Ctrl+C to exit)\n")
        while True:
            try:
                q = input("You: ").strip()
                if not q:
                    continue
                answer = run_agent(agent, q)
                click.echo(f"\nAgent: {answer}\n")
            except (KeyboardInterrupt, EOFError):
                click.echo("\nBye!")
                break


if __name__ == "__main__":
    main()
