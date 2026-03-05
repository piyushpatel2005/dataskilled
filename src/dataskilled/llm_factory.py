"""Factory for creating LLM instances by provider."""

from typing import Callable

from langchain_core.language_models import BaseChatModel

DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "mistral": "mistral-small-latest",
}


def _create_openai(model_name: str, **kwargs) -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=model_name, temperature=0, **kwargs)


def _create_mistral(model_name: str, **kwargs) -> BaseChatModel:
    from langchain_mistralai import ChatMistralAI

    return ChatMistralAI(model=model_name, temperature=0, **kwargs)


class LLMFactory:
    """Factory for creating chat LLMs by provider name."""

    _registry: dict[str, Callable[..., BaseChatModel]] = {
        "openai": _create_openai,
        "mistral": _create_mistral,
    }

    @classmethod
    def register(cls, provider: str, creator: Callable[..., BaseChatModel]) -> None:
        """Register a new provider."""
        cls._registry[provider] = creator

    @classmethod
    def create(cls, provider: str, model_name: str | None = None, **kwargs) -> BaseChatModel:
        """Create an LLM for the given provider.

        Args:
            provider: Provider name (e.g., "openai", "mistral").
            model_name: Model name. Defaults to provider's default if not given.
            **kwargs: Additional arguments passed to the creator.
        """
        if provider not in cls._registry:
            raise ValueError(
                f"Unknown provider: {provider}. "
                f"Available: {', '.join(cls._registry)}"
            )
        if model_name is None:
            model_name = DEFAULT_MODELS.get(provider, "gpt-4o-mini")
        return cls._registry[provider](model_name, **kwargs)
