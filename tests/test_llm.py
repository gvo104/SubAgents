import pytest

import config
from agent import llm


@pytest.mark.parametrize("provider,url_key,token_key,model", [
    ("litellm", "OPENAI_BASE_URL", "OPENAI_API_KEY", "qwen3.8-27b"),
    ("routerai", "router_ai_adress", "router_ai_token", "qwen/qwen3.8-27b"),
])
def test_provider_configuration(monkeypatch, provider, url_key, token_key, model):
    monkeypatch.setattr(config, "LLM_PROVIDER", provider)
    monkeypatch.setenv(url_key, "https://example.org/v1/")
    monkeypatch.setenv(token_key, "secret-test-token")
    monkeypatch.setattr(llm, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(llm, "ChatOpenAI", lambda **kwargs: kwargs)
    result = llm.create_chat_model()
    assert result["model"] == model
    assert result["base_url"] == "https://example.org/v1"
    assert result["api_key"] == "secret-test-token"
    assert ("extra_body" in result) == (provider == "litellm")
    assert ("reasoning_effort" in result) == (provider == "litellm")


def test_missing_credentials_and_unknown_provider(monkeypatch):
    monkeypatch.setattr(llm, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(config, "LLM_PROVIDER", "routerai")
    monkeypatch.delenv("router_ai_token", raising=False)
    with pytest.raises(ValueError, match="router_ai_token"):
        llm.create_chat_model()
    monkeypatch.setattr(config, "LLM_PROVIDER", "unknown")
    with pytest.raises(ValueError, match="LLM_PROVIDER"):
        llm.create_chat_model()
