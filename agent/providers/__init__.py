"""Provider registry: look up a provider by name or by model."""

from __future__ import annotations

from collections.abc import Iterable

from .anthropic_provider import AnthropicProvider
from .base import (
    REASONING_LEVELS,
    Provider,
    ProviderResult,
    Reasoning,
    UnsupportedSetting,
    Usage,
)
from .openai_provider import OpenAIProvider

PROVIDERS: dict[str, type[Provider]] = {
    "anthropic": AnthropicProvider,
    "openai": OpenAIProvider,
}

_instances: dict[str, Provider] = {}


def get_provider(name: str) -> Provider:
    if name not in PROVIDERS:
        raise ValueError(f"Unknown provider '{name}'. Choose from {', '.join(PROVIDERS)}")
    if name not in _instances:
        _instances[name] = PROVIDERS[name]()
    return _instances[name]


def provider_for(model: str) -> str:
    """The provider that serves ``model``: the one that prices it, otherwise judged from the name."""
    for name in PROVIDERS:
        if model in get_provider(name).models():
            return name
    if model.startswith("claude-"):
        return "anthropic"
    if model.startswith(("gpt-", "o1", "o3", "o4")):
        return "openai"
    raise ValueError(f"Can't tell which provider model '{model}' belongs to")


def default_models(providers: Iterable[str] | None = None) -> list[str]:
    """Every priced model of the given providers.

    With ``None``, providers without an API key are left out so a default run doesn't fail on them. Naming a
    provider includes it either way (its calls then fail with a clear message). An empty list gives no models.
    """
    if providers is None:
        names = [name for name in PROVIDERS if get_provider(name).configured()]
    else:
        names = list(providers)
    for name in names:
        get_provider(name)  # raises for an unknown name
    return [model for name in names for model in get_provider(name).models()]


__all__ = [
    "AnthropicProvider",
    "OpenAIProvider",
    "PROVIDERS",
    "REASONING_LEVELS",
    "Provider",
    "ProviderResult",
    "Reasoning",
    "UnsupportedSetting",
    "Usage",
    "default_models",
    "get_provider",
    "provider_for",
]
