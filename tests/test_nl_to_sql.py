"""
Test natural language to SQL functionality.

Run: uv run pytest tests/test_nl_to_sql.py -v
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env so OPENAI_API_KEY is available
load_dotenv(Path(__file__).parent.parent / ".env")
import sqlite3
import pytest

PROJECT_ROOT = Path(__file__).parent.parent
DB_PATH = PROJECT_ROOT / "data" / "sample.db"
DB_URL = f"sqlite:///{DB_PATH}"


@pytest.fixture(scope="module")
def sample_db():
    """Create sample DB for tests."""
    from dataskilled.scripts.load_data import create_sample_db

    create_sample_db()
    yield DB_PATH
    # Cleanup optional


@pytest.fixture
def db_connection(sample_db):
    """Provide a DB connection for result verification."""
    return sqlite3.connect(sample_db)


def test_load_data_creates_tables(sample_db):
    """Verify load_data creates expected tables."""
    conn = sqlite3.connect(sample_db)
    cur = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    )
    tables = [r[0] for r in cur.fetchall()]
    conn.close()
    assert "olympics" in tables
    assert "stocks" in tables


def test_olympics_data(db_connection):
    """Verify olympics table has expected data."""
    cur = db_connection.execute(
        "SELECT winner, COUNT(*) as cnt FROM olympics GROUP BY winner"
    )
    rows = cur.fetchall()
    assert len(rows) >= 1
    # Eliud Kipchoge should have multiple marathon wins
    winners = [r[0] for r in rows]
    assert "Eliud Kipchoge" in winners


def test_stocks_data(db_connection):
    """Verify stocks table has expected data."""
    cur = db_connection.execute(
        "SELECT symbol, company_name, close_price FROM stocks WHERE symbol = 'AAPL'"
    )
    rows = cur.fetchall()
    assert len(rows) >= 1
    symbols = [r[0] for r in rows]
    assert "AAPL" in symbols


def test_nl_to_sql_agent_integration(sample_db):
    """Test the agent can answer a natural language question (requires OPENAI_API_KEY)."""
    if not os.getenv("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY not set")

    from dataskilled.agent import create_data_agent, run_agent

    agent = create_data_agent(db_url=DB_URL)
    answer = run_agent(agent, "How many tables are in the database?")

    assert answer
    assert "No response" not in answer


def test_agent_with_knowledge(sample_db):
    """Test agent with knowledge base (requires OPENAI_API_KEY and loaded knowledge)."""
    if not os.getenv("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY not set")

    from dataskilled.agent import create_data_agent, run_agent
    from dataskilled.knowledge.base import KnowledgeBase

    kb_path = PROJECT_ROOT / "src" / "dataskilled" / "knowledge"
    if not kb_path.exists():
        pytest.skip("Knowledge directory not found")

    kb = KnowledgeBase(persist_directory=".chroma_db_test")
    kb.clear()
    kb.load_txt_files(kb_path)

    agent = create_data_agent(db_url=DB_URL, knowledge_base=kb)
    answer = run_agent(
        agent,
        "Who won the most Olympic gold medals?",
    )

    assert answer
    # Cleanup test chroma
    import shutil
    if (PROJECT_ROOT / ".chroma_db_test").exists():
        shutil.rmtree(PROJECT_ROOT / ".chroma_db_test")


def test_agent_with_stocks_knowledge(sample_db):
    """Test agent with stocks/financial knowledge (requires OPENAI_API_KEY)."""
    if not os.getenv("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY not set")

    from dataskilled.agent import create_data_agent, run_agent
    from dataskilled.knowledge.base import KnowledgeBase

    kb_path = PROJECT_ROOT / "src" / "dataskilled" / "knowledge"
    if not kb_path.exists():
        pytest.skip("Knowledge directory not found")

    kb = KnowledgeBase(persist_directory=".chroma_db_test_stocks")
    kb.clear()
    kb.load_txt_files(kb_path)

    agent = create_data_agent(db_url=DB_URL, knowledge_base=kb)
    answer = run_agent(
        agent,
        "What was the highest closing price for Apple stock in January 2024?",
    )

    assert answer
    assert "No response" not in answer
    # Cleanup test chroma
    import shutil
    if (PROJECT_ROOT / ".chroma_db_test_stocks").exists():
        shutil.rmtree(PROJECT_ROOT / ".chroma_db_test_stocks")
