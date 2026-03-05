"""SQL execution tool with safety guards."""

from sqlalchemy import create_engine, text
from sqlalchemy.exc import DatabaseError, OperationalError

from langchain_core.tools import tool


DANGEROUS_KEYWORDS = [
    "drop", "delete", "truncate", "insert", "update",
    "alter", "create", "replace", "grant", "revoke",
]


def create_execute_sql_tool(db_url: str):
    """Create execute_sql tool with database connection."""

    engine = create_engine(db_url)

    @tool
    def execute_sql(query: str, limit: int = 50) -> str:
        """Execute a read-only SQL query and return results.

        Args:
            query: SQL SELECT query to execute.
            limit: Max rows to return (default 50).
        """
        sql = query.strip().lower()
        if not sql.startswith("select") and not sql.startswith("with"):
            return "Error: Only SELECT queries are allowed."

        for kw in DANGEROUS_KEYWORDS:
            if f" {kw} " in f" {sql} " or sql.startswith(f"{kw} "):
                return f"Error: Query contains forbidden keyword: {kw}"

        if "limit" not in sql and "limit" not in query:
            query = query.rstrip().rstrip(";") + f" LIMIT {limit}"

        try:
            with engine.connect() as conn:
                result = conn.execute(text(query))
                rows = result.fetchall()
                col_names = list(result.keys())

                if not rows:
                    return "No rows returned."

                lines = ["| " + " | ".join(col_names) + " |"]
                lines.append("| " + " | ".join(["---"] * len(col_names)) + " |")
                for row in rows:
                    vals = [str(v)[:50] if v is not None else "NULL" for v in row]
                    lines.append("| " + " | ".join(vals) + " |")

                return "\n".join(lines)

        except OperationalError as e:
            return f"Error: {str(e)}"
        except DatabaseError as e:
            return f"Error: {str(e)}"

    execute_sql.name = "execute_sql"
    return execute_sql
