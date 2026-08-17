"""Language model access for the RAG pipeline.

Deliberately narrow: this module knows how to *get* a chat model. It knows
nothing about prompts, retrieval, or context building, which live in
``prompts.py`` and ``rag_pipeline.py``. That separation is what makes the Final
Milestone's two-model comparison a loop over a model name rather than a fork in
the pipeline.

Two providers, one interface:

    get_llm()                        # utils.LLM_MODEL on Groq
    get_llm("openai/gpt-oss-20b")    # comparison model, same key
    get_llm("ollama:llama3.1:8b")    # local, no key, no quota

Both return a LangChain chat model, so callers never branch on provider.

Check that it works before building on it:

    python src/llm.py --check
    python src/llm.py --check --model ollama:llama3.1:8b
"""

import argparse
import os
import time

from utils import (
    LLM_LOCAL_MODEL,
    LLM_MODEL,
    LLM_NUM_CTX,
    LLM_TEMPERATURE,
    REPO_ROOT,
)

# Models prefixed with this run on a local Ollama server rather than Groq.
OLLAMA_PREFIX = "ollama:"

_DOTENV_LOADED = False


def _load_env():
    """Load ``.env`` from the repo root, once per process.

    Notes
    -----
    Called lazily rather than at import so that importing this module has no
    side effects and never fails on a missing key. Credential problems should
    surface when a model is requested, with an actionable message.
    """
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env")
    _DOTENV_LOADED = True


def resolve_provider(model):
    """Split a model identifier into its provider and bare model name.

    Parameters
    ----------
    model : str
        Either a Groq model id such as ``"openai/gpt-oss-120b"``, or a local
        model prefixed with ``"ollama:"``.

    Returns
    -------
    tuple of (str, str)
        ``(provider, model_name)`` where provider is ``"groq"`` or ``"ollama"``.

    Notes
    -----
    A Groq id may itself contain a slash, as ``openai/gpt-oss-120b`` does. Only
    the ``ollama:`` prefix selects a provider; everything else goes to Groq
    unchanged.

    Examples
    --------
    >>> resolve_provider("openai/gpt-oss-120b")
    ('groq', 'openai/gpt-oss-120b')
    >>> resolve_provider("ollama:llama3.1:8b")
    ('ollama', 'llama3.1:8b')
    """
    if model.startswith(OLLAMA_PREFIX):
        return "ollama", model[len(OLLAMA_PREFIX) :]
    return "groq", model


def _groq_llm(model_name, temperature, **kwargs):
    """Build a ChatGroq client, failing with guidance if the key is unusable.

    Parameters
    ----------
    model_name : str
        Groq model id.
    temperature : float
        Sampling temperature.
    **kwargs
        Passed through to ``ChatGroq``.

    Returns
    -------
    langchain_groq.ChatGroq
        A configured chat model.

    Raises
    ------
    RuntimeError
        If ``GROQ_API_KEY`` is absent from the environment and ``.env``.
    """
    _load_env()
    if not os.environ.get("GROQ_API_KEY"):
        raise RuntimeError(
            "GROQ_API_KEY is not set. Copy .env.example to .env and add a key "
            "from https://console.groq.com/keys, or use a local model with "
            f"get_llm('{LLM_LOCAL_MODEL}')."
        )

    from langchain_groq import ChatGroq

    return ChatGroq(model=model_name, temperature=temperature, **kwargs)


def _ollama_llm(model_name, temperature, num_ctx, **kwargs):
    """Build a ChatOllama client with an explicit context window.

    Parameters
    ----------
    model_name : str
        Ollama model tag, for example ``"llama3.1:8b"``.
    temperature : float
        Sampling temperature.
    num_ctx : int
        Context window in tokens.
    **kwargs
        Passed through to ``ChatOllama``.

    Returns
    -------
    langchain_ollama.ChatOllama
        A configured chat model.

    Notes
    -----
    `num_ctx` is set explicitly because Ollama defaults to 2048 tokens no matter
    what the model supports, and silently discards the overflow. Our RAG
    contexts routinely exceed that, so relying on the default would mean the
    model answering from a fragment of the retrieved evidence with no error.

    Setting it here rather than in Ollama's desktop settings keeps the behaviour
    in version control, so a fresh clone works without anyone adjusting a slider.
    """
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=model_name, temperature=temperature, num_ctx=num_ctx, **kwargs
    )


def get_llm(model=None, temperature=None, num_ctx=None, **kwargs):
    """Return a chat model, choosing the provider from the model name.

    Parameters
    ----------
    model : str or None, optional
        Model identifier. ``"ollama:"``-prefixed names run locally; anything
        else goes to Groq. None uses ``utils.LLM_MODEL``.
    temperature : float or None, optional
        Sampling temperature. None uses ``utils.LLM_TEMPERATURE`` (0.0).
    num_ctx : int or None, optional
        Context window for local models only. None uses ``utils.LLM_NUM_CTX``.
    **kwargs
        Passed through to the underlying LangChain chat class.

    Returns
    -------
    langchain_core.language_models.BaseChatModel
        A configured chat model.

    Raises
    ------
    RuntimeError
        If a Groq model is requested without ``GROQ_API_KEY`` set.

    Examples
    --------
    >>> llm = get_llm()  # doctest: +SKIP
    >>> llm.invoke("Say OK").content  # doctest: +SKIP
    'OK'
    """
    model = model or LLM_MODEL
    temperature = LLM_TEMPERATURE if temperature is None else temperature
    provider, model_name = resolve_provider(model)

    if provider == "ollama":
        return _ollama_llm(
            model_name,
            temperature,
            LLM_NUM_CTX if num_ctx is None else num_ctx,
            **kwargs,
        )
    return _groq_llm(model_name, temperature, **kwargs)


def health_check(model=None, prompt="Reply with exactly: OK"):
    """Send a trivial prompt and report whether the model answered.

    Parameters
    ----------
    model : str or None, optional
        Model identifier, as for :func:`get_llm`.
    prompt : str, optional
        The probe prompt.

    Returns
    -------
    dict
        Keys ``model``, ``provider``, ``ok``, ``elapsed_s``, and either
        ``response`` or ``error``.

    Notes
    -----
    Distinguishes "the LLM layer is broken" from "the RAG pipeline is broken",
    which is worth the few lines the first time a key expires.
    """
    model = model or LLM_MODEL
    provider, _ = resolve_provider(model)
    started = time.perf_counter()
    try:
        response = get_llm(model).invoke(prompt)
        return {
            "model": model,
            "provider": provider,
            "ok": True,
            "elapsed_s": round(time.perf_counter() - started, 2),
            "response": response.content.strip(),
        }
    except Exception as exc:
        return {
            "model": model,
            "provider": provider,
            "ok": False,
            "elapsed_s": round(time.perf_counter() - started, 2),
            "error": f"{type(exc).__name__}: {exc}",
        }


def main():
    """Check that a model responds, from the command line."""
    parser = argparse.ArgumentParser(description="Check LLM connectivity.")
    parser.add_argument("--check", action="store_true", help="run a health check")
    parser.add_argument("--model", default=None, help="model id, or ollama:<tag>")
    parser.add_argument(
        "--all", action="store_true", help="check every configured model"
    )
    args = parser.parse_args()

    if args.all:
        from utils import LLM_COMPARISON_MODEL

        models = [LLM_MODEL, LLM_COMPARISON_MODEL, LLM_LOCAL_MODEL]
    else:
        models = [args.model or LLM_MODEL]

    for model in models:
        result = health_check(model)
        status = "ok  " if result["ok"] else "FAIL"
        detail = result.get("response") or result.get("error", "")
        print(
            f"  [{status}] {result['provider']:<7} {model:<28}"
            f"{result['elapsed_s']:>6.2f}s  {detail[:60]}"
        )


if __name__ == "__main__":
    main()
