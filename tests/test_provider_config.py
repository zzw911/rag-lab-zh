"""Provider configuration tests never make network requests."""
import pytest

from src.embedding import OpenAICompatibleEmbedding
from src.llm import OpenAICompatibleLLM


@pytest.mark.parametrize("provider,prefix", [
    (OpenAICompatibleLLM, "RAG_LLM"),
    (OpenAICompatibleEmbedding, "RAG_EMBEDDING"),
])
def test_provider_requires_explicit_configuration(monkeypatch, provider, prefix):
    for name in ("API_KEY", "MODEL", "BASE_URL"):
        monkeypatch.delenv(f"{prefix}_{name}", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "unused")
    monkeypatch.setenv(f"{prefix}_BASE_URL", "https://example.invalid/v1/")
    monkeypatch.setenv(f"{prefix}_MODEL", "test-model")
    with pytest.raises(RuntimeError, match=prefix):
        provider()
    monkeypatch.setenv(f"{prefix}_API_KEY", "test-only")
    client = provider()
    assert client.api_key == "test-only"
    assert client.base_url == "https://example.invalid/v1"
    assert client.model == "test-model"
