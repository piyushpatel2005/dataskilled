# Dataskilled

A **self-learning data agent** built with LangChain and LangGraph. Converts natural language to SQL, grounds answers in a knowledge base, and improves with every query.

Inspired by [OpenAI's in-house data agent](https://openai.com/index/inside-our-in-house-data-agent/) and the [Dash](https://github.com/agno-agi/dash) project.

## Features

- **Natural language to SQL** — Ask questions in plain English, get SQL and insights
- **Knowledge base** — Load `.txt` files for schema notes, business rules, query patterns
- **Self-learning** — Saves error patterns and fixes for future queries
- **SQLite support** — Test locally with no external database

## Get Started

```bash
# Clone and enter
cd dataskilled

# Install dependencies (requires Python 3.10+)
uv sync

# Set your API key (OpenAI or Mistral)
export OPENAI_API_KEY=sk-...   # for OpenAI
# export MISTRAL_API_KEY=...   # for Mistral (set LLM_PROVIDER=mistral)

# Load sample data into SQLite
uv run python -m dataskilled.scripts.load_data

# Load knowledge from txt files (optional)
uv run python -m dataskilled.scripts.load_knowledge

# Ask a question
uv run python main.py "Who won the most Olympic gold medals?"

# Use Mistral AI (env or CLI)
LLM_PROVIDER=mistral uv run python main.py "Your question"
uv run python main.py --llm-provider mistral --model-name mistral-small-latest "Your question"
```

## Architecture

```mermaid
flowchart TB
    subgraph Startup["Startup"]
        A[main.py] --> B{DB exists?}
        B -->|No| C[create_sample_db]
        C --> D[Create Agent]
        B -->|Yes| D
        D --> E[Load KB + Learnings if present]
    end

    subgraph Query["Query Flow"]
        F[User Question] --> G[Agent Node]
        G --> H[Search Knowledge Base]
        G --> I[Search Learnings]
        H --> J[Augment context]
        I --> J
        J --> K[LLM with tools]
        K --> L{Tool calls?}
        L -->|Yes| M[Tool Node]
        M --> N[introspect_schema]
        M --> O[execute_sql]
        M --> P[save_learning]
        N --> G
        O --> G
        P --> G
        L -->|No| Q[Final Answer]
    end

    subgraph Stores["Data Stores"]
        R[(SQLite)]
        S[(Chroma KB)]
        T[(Chroma Learnings)]
    end

    E --> F
    N --> R
    O --> R
    P --> T
    H --> S
    I --> T
```

## Project Structure

```
dataskilled/
├── src/dataskilled/
│   ├── agent.py          # LangGraph agent
│   ├── knowledge/        # Knowledge base (Chroma + txt files)
│   │   ├── base.py       # KnowledgeBase class
│   │   └── schema_notes.txt
│   ├── learnings/        # Self-learning store
│   ├── tools/            # introspect_schema, execute_sql, save_learning
│   └── scripts/          # load_data, load_knowledge
├── data/                 # SQLite database (created by load_data)
├── main.py               # CLI entry point
└── tests/
```

## Adding Knowledge

Place `.txt` files in `src/dataskilled/knowledge/` or any directory:

```
# schema_notes.txt
Table: drivers_championship
- position is TEXT - use position = '1' for champion

Table: constructors_championship
- position is INTEGER - use position = 1 for champion
```

Load with:

```bash
uv run python -m dataskilled.scripts.load_knowledge
uv run python -m dataskilled.scripts.load_knowledge --path ./my_docs
uv run python -m dataskilled.scripts.load_knowledge --recreate  # Clear and reload
```

## Self-Learning

When the agent fixes an error (e.g., type mismatch), it can save a learning:

```
save_learning(
  title="drivers_championship position is TEXT",
  learning="Use position = '1' not position = 1"
)
```

Future queries retrieve these learnings automatically.

## Tests

```bash
uv sync --extra dev
uv run pytest tests/ -v
```

Tests that require `OPENAI_API_KEY` are skipped if not set.

## Environment Variables

| Variable          | Required              | Description                    |
|-------------------|-----------------------|--------------------------------|
| `OPENAI_API_KEY`  | When using OpenAI     | OpenAI API key                 |
| `MISTRAL_API_KEY` | When using Mistral   | Mistral API key                |
| `LLM_PROVIDER`    | No (default: openai) | `openai` or `mistral`          |
| `LLM_MODEL_NAME`  | No                    | Model name (e.g., gpt-4o-mini)|

CLI options `--llm-provider` and `--model-name` override env vars.

**Note:** Knowledge base and learnings always use OpenAI embeddings (even with Mistral LLM). Set `OPENAI_API_KEY` to use them.

## License

MIT
