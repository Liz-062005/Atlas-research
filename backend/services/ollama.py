"""Local Ollama service and model availability checks."""

import os
from urllib.parse import urlsplit, urlunsplit

import httpx


def _ollama_url() -> str | None:
    base_url = os.getenv("OPENAI_BASE_URL", "")
    parsed = urlsplit(base_url)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
        return None
    path = parsed.path.removesuffix("/")
    if path.endswith("/v1"):
        path = path[:-3]
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def _model_is_available(configured: str, available: set[str]) -> bool:
    configured = configured.strip().casefold()
    if not configured:
        return False
    if configured in available:
        return True
    return ":" not in configured and f"{configured}:latest" in available


def get_ollama_status() -> dict[str, bool]:
    """Return readiness booleans without exposing endpoint credentials or secrets."""
    base_url = _ollama_url()
    if base_url is None:
        return {
            "ollama_configured": False,
            "ollama_available": False,
            "chat_model_available": False,
            "embedding_model_available": False,
        }

    status = {
        "ollama_configured": True,
        "ollama_available": False,
        "chat_model_available": False,
        "embedding_model_available": False,
    }
    try:
        response = httpx.get(f"{base_url}/api/tags", timeout=httpx.Timeout(2.0, connect=1.0))
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError):
        return status

    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        return status

    available = {
        model["name"].casefold()
        for model in models
        if isinstance(model, dict) and isinstance(model.get("name"), str)
    }
    status["ollama_available"] = True
    status["chat_model_available"] = _model_is_available(
        os.getenv("OPENAI_MODEL", "llama3.2:1b"), available
    )
    status["embedding_model_available"] = _model_is_available(
        os.getenv("OPENAI_EMBEDDING_MODEL", "nomic-embed-text"), available
    )
    return status
