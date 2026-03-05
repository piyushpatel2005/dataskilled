"""Save learning tool for self-learning."""

from langchain_core.tools import tool

from dataskilled.learnings.store import LearningsStore


def create_save_learning_tool(learnings_store: LearningsStore):
    """Create save_learning tool with learnings store injected."""

    @tool
    def save_learning(title: str, learning: str) -> str:
        """Save a discovered learning after fixing an error or getting user feedback.

        Call when you fix a type error, discover a date format, or learn something
        that will help with future queries.

        Args:
            title: Short title (e.g., "drivers_championship position is TEXT")
            learning: The learning/fix (e.g., "Use position = '1' not position = 1")
        """
        if not title or not title.strip():
            return "Error: Title required."
        if not learning or not learning.strip():
            return "Error: Learning required."
        return learnings_store.save_learning(title.strip(), learning.strip())

    save_learning.name = "save_learning"
    return save_learning
