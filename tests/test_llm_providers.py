"""The openai slot can be pointed at any OpenAI-compatible server.

No network and no real keys: ChatOpenAI is built but never invoked, so these
tests only check what the factory passes to it.
"""
import os

import pytest

from utils import llm_utils


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """Start every test with no provider env vars and no blacklisted providers."""
    for var in ("OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_BASE_URL",
                "GROQ_API_KEY", "GROQ_MODEL", "GOOGLE_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(var, raising=False)
    llm_utils.EXHAUSTED_PROVIDERS.clear()
    yield
    llm_utils.EXHAUSTED_PROVIDERS.clear()


def _base_url_of(llm):
    """The base URL langchain_openai ended up with, as a string ('' if default)."""
    return str(getattr(llm, "openai_api_base", None) or "")


def test_no_key_returns_none():
    assert llm_utils.get_llm_instance("openai") is None


def test_default_is_openai_itself(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    llm = llm_utils.get_llm_instance("openai")
    assert llm is not None
    assert llm.model_name == "gpt-4o-mini"
    # unset OPENAI_BASE_URL must not pin a custom host
    assert "openrouter" not in _base_url_of(llm)


def test_model_override(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o")
    assert llm_utils.get_llm_instance("openai").model_name == "gpt-4o"


def test_base_url_override(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-or-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("OPENAI_MODEL", "meta-llama/llama-3.3-70b-instruct")
    llm = llm_utils.get_llm_instance("openai")
    assert _base_url_of(llm) == "https://openrouter.ai/api/v1"
    assert llm.model_name == "meta-llama/llama-3.3-70b-instruct"


def test_local_ollama_base_url(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "ollama")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("OPENAI_MODEL", "llama3.1")
    llm = llm_utils.get_llm_instance("openai")
    assert _base_url_of(llm) == "http://localhost:11434/v1"


@pytest.mark.parametrize("value", ["", "   "])
def test_blank_base_url_is_ignored(monkeypatch, value):
    """An empty OPENAI_BASE_URL in .env must behave as if unset, not as a bad host."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", value)
    llm = llm_utils.get_llm_instance("openai")
    assert llm is not None
    assert _base_url_of(llm).strip() in ("", "https://api.openai.com/v1")


def test_base_url_does_not_leak_into_groq(monkeypatch):
    """OPENAI_BASE_URL must affect only the openai slot."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    llm = llm_utils.get_llm_instance("groq")
    assert llm is not None
    assert "openrouter" not in str(getattr(llm, "groq_api_base", "") or "")


def test_base_url_alone_without_key_still_none(monkeypatch):
    """A base URL is not a credential: without a key the slot stays unused."""
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    assert llm_utils.get_llm_instance("openai") is None
