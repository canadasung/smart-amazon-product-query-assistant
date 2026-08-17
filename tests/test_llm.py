"""Tests for the LLM access layer.

Actual generation needs network or a running Ollama server, so these cover the
parts that fail silently or confusingly: provider routing, default resolution,
and the error raised when credentials are missing. Live calls belong in
`python src/llm.py --all`, not in the test suite.
"""

import pytest

import llm as llm_module
from llm import get_llm, resolve_provider
from utils import LLM_LOCAL_MODEL, LLM_MODEL, LLM_NUM_CTX

# --- provider routing ------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("openai/gpt-oss-120b", ("groq", "openai/gpt-oss-120b")),
        ("openai/gpt-oss-20b", ("groq", "openai/gpt-oss-20b")),
        ("qwen/qwen3.6-27b", ("groq", "qwen/qwen3.6-27b")),
        ("llama-3.3-70b-versatile", ("groq", "llama-3.3-70b-versatile")),
        ("ollama:llama3.1:8b", ("ollama", "llama3.1:8b")),
        ("ollama:granite4.1:8b", ("ollama", "granite4.1:8b")),
    ],
)
def test_resolve_provider(model, expected):
    """Routing is by prefix, and must survive colons inside the model tag.

    A Groq id may contain a slash of its own (``openai/gpt-oss-120b``), which
    must not be mistaken for a provider prefix. Only ``ollama:`` selects one.
    """
    assert resolve_provider(model) == expected


def test_openai_prefix_does_not_mean_openai():
    """`openai/gpt-oss-20b` is served by Groq, not by OpenAI.

    The prefix names the model's origin. Routing it to an OpenAI endpoint would
    require a key the project never asks for.
    """
    provider, _ = resolve_provider("openai/gpt-oss-20b")
    assert provider == "groq"


# --- credential handling ---------------------------------------------------


def test_missing_groq_key_raises_actionable_error(monkeypatch):
    """A missing key must say what to do, not surface a library error.

    An expired key already cost time once in this project; the message names
    .env, the console URL, and the local-model escape hatch.
    """
    monkeypatch.setattr(llm_module, "_DOTENV_LOADED", True)  # skip .env loading
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(RuntimeError) as excinfo:
        get_llm(LLM_MODEL)

    message = str(excinfo.value)
    assert ".env" in message
    assert "console.groq.com" in message
    assert LLM_LOCAL_MODEL in message


def test_local_model_needs_no_key(monkeypatch):
    """Ollama must work with no credentials at all."""
    monkeypatch.setattr(llm_module, "_DOTENV_LOADED", True)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    model = get_llm(LLM_LOCAL_MODEL)
    assert model is not None


# --- defaults --------------------------------------------------------------


def test_local_model_sets_num_ctx_explicitly():
    """The single most important default in this module.

    Ollama uses a 2048-token context regardless of model capability and
    silently discards the overflow. Our RAG contexts average about 4,000 tokens
    and peak above 6,000, so leaving this unset would mean answering from a
    fragment of the retrieved evidence with no error raised.
    """
    model = get_llm(LLM_LOCAL_MODEL)
    assert model.num_ctx == LLM_NUM_CTX
    assert model.num_ctx > 6000, "must exceed our measured peak RAG context"


def test_temperature_defaults_to_zero():
    """Prompt-variant experiments need the prompt to be the only variable."""
    assert get_llm(LLM_LOCAL_MODEL).temperature == 0.0


def test_temperature_is_overridable():
    """Determinism is the default, not a restriction."""
    assert get_llm(LLM_LOCAL_MODEL, temperature=0.7).temperature == 0.7


def test_num_ctx_is_overridable():
    """Larger contexts cost KV-cache memory, so callers can tune it."""
    assert get_llm(LLM_LOCAL_MODEL, num_ctx=16384).num_ctx == 16384


def test_importing_llm_module_does_no_credential_work(monkeypatch):
    """Importing must never fail on a missing key.

    Constructing the client at import time would break unrelated code, and
    would have made the expired-key incident far more confusing.
    """
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    import importlib

    reloaded = importlib.reload(llm_module)  # must not raise
    assert hasattr(reloaded, "get_llm")
