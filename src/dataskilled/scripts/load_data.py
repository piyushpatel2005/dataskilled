"""
Load sample data into SQLite for testing.

Usage: uv run python -m dataskilled.scripts.load_data
"""

import sqlite3
from pathlib import Path

from dataskilled.paths import PROJECT_ROOT

DB_PATH = PROJECT_ROOT / "data" / "sample.db"


def create_sample_db():
    """Create SQLite DB with sample tables."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)

    conn.executescript("""
        CREATE TABLE IF NOT EXISTS olympics (
            event TEXT,
            year INTEGER,
            winner TEXT,
            country TEXT
        );

        CREATE TABLE IF NOT EXISTS stocks (
            symbol TEXT,
            company_name TEXT,
            trade_date TEXT,
            open_price REAL,
            close_price REAL,
            volume INTEGER
        );

        DELETE FROM olympics;
        DELETE FROM stocks;
    """)

    conn.executemany(
        "INSERT INTO olympics VALUES (?, ?, ?, ?)",
        [
            ("100m Sprint", 2024, "Noah Lyles", "USA"),
            ("100m Sprint", 2020, "Marcell Jacobs", "Italy"),
            ("100m Sprint", 2016, "Usain Bolt", "Jamaica"),
            ("Marathon", 2024, "Eliud Kipchoge", "Kenya"),
            ("Marathon", 2020, "Eliud Kipchoge", "Kenya"),
            ("Marathon", 2016, "Eliud Kipchoge", "Kenya"),
            ("Swimming 100m Freestyle", 2024, "Pan Zhanle", "China"),
            ("Swimming 100m Freestyle", 2020, "Caeleb Dressel", "USA"),
            ("Swimming 100m Freestyle", 2016, "Kyle Chalmers", "Australia"),
            ("Long Jump", 2024, "Miltiadis Tentoglou", "Greece"),
            ("Long Jump", 2020, "Miltiadis Tentoglou", "Greece"),
            ("Long Jump", 2016, "Jeff Henderson", "USA"),
            ("Javelin Throw", 2024, "Neeraj Chopra", "India"),
            ("Javelin Throw", 2020, "Neeraj Chopra", "India"),
            ("Javelin Throw", 2016, "Thomas Röhler", "Germany"),
        ],
    )

    conn.executemany(
        "INSERT INTO stocks VALUES (?, ?, ?, ?, ?, ?)",
        [
            ("AAPL", "Apple Inc", "2024-01-15", 185.20, 188.50, 52_000_000),
            ("AAPL", "Apple Inc", "2024-01-16", 188.50, 191.20, 48_000_000),
            ("AAPL", "Apple Inc", "2024-01-17", 191.20, 189.80, 55_000_000),
            ("GOOGL", "Alphabet Inc", "2024-01-15", 138.50, 141.20, 22_000_000),
            ("GOOGL", "Alphabet Inc", "2024-01-16", 141.20, 143.80, 19_000_000),
            ("GOOGL", "Alphabet Inc", "2024-01-17", 143.80, 145.10, 21_000_000),
            ("MSFT", "Microsoft Corp", "2024-01-15", 388.00, 392.50, 18_000_000),
            ("MSFT", "Microsoft Corp", "2024-01-16", 392.50, 395.20, 16_000_000),
            ("MSFT", "Microsoft Corp", "2024-01-17", 395.20, 398.00, 20_000_000),
            ("AMZN", "Amazon.com Inc", "2024-01-15", 152.30, 155.80, 45_000_000),
            ("AMZN", "Amazon.com Inc", "2024-01-16", 155.80, 154.20, 42_000_000),
            ("AMZN", "Amazon.com Inc", "2024-01-17", 154.20, 158.50, 48_000_000),
            ("NVDA", "NVIDIA Corp", "2024-01-15", 520.00, 535.20, 35_000_000),
            ("NVDA", "NVIDIA Corp", "2024-01-16", 535.20, 542.80, 38_000_000),
            ("NVDA", "NVIDIA Corp", "2024-01-17", 542.80, 538.50, 40_000_000),
        ],
    )

    conn.commit()
    conn.close()
    print(f"Created {DB_PATH} with sample data")


if __name__ == "__main__":
    create_sample_db()
