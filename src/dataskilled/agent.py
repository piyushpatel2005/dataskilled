"""Self-learning data agent using LangGraph."""

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from dataskilled.knowledge.base import KnowledgeBase
from dataskilled.llm_factory import LLMFactory
from dataskilled.learnings.store import LearningsStore
from dataskilled.tools import (
    create_execute_sql_tool,
    create_introspect_schema_tool,
    create_save_learning_tool,
)

SYSTEM_PROMPT = """You are a self-learning data agent that converts natural language to SQL.

## Your workflow
1. Use introspect_schema to understand the database structure (call with table_name=None first to list tables).
2. Use execute_sql to run SELECT queries.
3. If a query fails due to type/format issues, fix it and use save_learning to remember the fix.
4. Provide insights, not just raw data.

## SQL rules
- Only SELECT queries. No DROP, DELETE, UPDATE, INSERT.
- Use LIMIT 50 by default.
- Specify columns explicitly, avoid SELECT *.
- Use ORDER BY for top-N queries.

## Self-learning
When you fix an error (e.g., position is TEXT so use '1' not 1), call save_learning to store it.
Future queries will retrieve these learnings automatically.

## Output
Return a clear, human-readable answer with the key findings."""


class AgentState(TypedDict):
    """State for the data agent graph."""

    messages: Annotated[list[BaseMessage], add_messages]


def create_data_agent(
    db_url: str,
    knowledge_base: KnowledgeBase | None = None,
    learnings_store: LearningsStore | None = None,
    provider: str = "openai",
    model_name: str | None = None,
):
    """Create a self-learning data agent graph.

    Args:
        db_url: SQLite/PostgreSQL connection URL.
        knowledge_base: Optional knowledge base for context.
        learnings_store: Optional learnings store for self-learning.
        provider: LLM provider - "openai" or "mistral".
        model_name: Model name. Defaults to gpt-4o-mini (openai) or mistral-small-latest (mistral).
    """
    llm = LLMFactory.create(provider=provider, model_name=model_name)

    introspect_schema = create_introspect_schema_tool(db_url)
    execute_sql = create_execute_sql_tool(db_url)

    tools = [
        introspect_schema,
        execute_sql,
    ]
    if learnings_store:
        tools.append(create_save_learning_tool(learnings_store))

    llm_with_tools = llm.bind_tools(tools)

    def agent_node(state: AgentState) -> dict:
        """Main agent node - retrieves context and invokes LLM."""
        messages = list(state["messages"])
        last_message = messages[-1]

        # Prepend system prompt if not present
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

        if isinstance(last_message, HumanMessage):
            query = last_message.content
            context_parts = []

            if knowledge_base:
                kb_chunks = knowledge_base.search(query, k=3)
                if kb_chunks:
                    context_parts.append(
                        "## Knowledge Base\n" + "\n\n".join(kb_chunks)
                    )

            if learnings_store:
                learnings = learnings_store.search_learnings(query, k=2)
                if learnings:
                    context_parts.append(
                        "## Relevant Learnings\n" + "\n\n".join(learnings)
                    )

            if context_parts:
                context = "\n\n---\n\n".join(context_parts)
                augmented = HumanMessage(
                    content=f"{context}\n\n---\n\nUser question: {query}"
                )
                messages = [*messages[:-1], augmented]

        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    def should_continue(state: AgentState) -> Literal["tools", "__end__"]:
        """Route to tools or end."""
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return "__end__"

    tool_node = ToolNode(tools)

    graph = StateGraph(AgentState)

    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)

    graph.add_edge("__start__", "agent")
    graph.add_conditional_edges("agent", should_continue)
    graph.add_edge("tools", "agent")
    return graph.compile()


def run_agent(
    agent,
    question: str,
) -> str:
    """Run the agent with a question and return the final response."""
    result = agent.invoke({"messages": [HumanMessage(content=question)]})
    messages = result["messages"]
    for m in reversed(messages):
        if isinstance(m, AIMessage) and not m.tool_calls:
            return m.content
    return "No response generated."
