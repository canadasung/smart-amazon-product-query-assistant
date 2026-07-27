"""Web search tool, for information the review corpus cannot contain.

Milestone 2 Step 4. The corpus is a fixed snapshot of Amazon Reviews 2023, so
two kinds of question are unanswerable from it no matter how good retrieval is:

- **Current price and availability.** Corpus prices are frozen at collection
  time and drift. A COSTWAY dishwasher listed at $289.99 in the corpus was
  $275.99 on the web when this was written.
- **Anything about a product's price at all**, for the roughly half of products
  where `price` is null.

Web results are kept in a **separate, clearly labelled block** rather than mixed
into the product context. That boundary matters: the whole grounding guarantee
is that a claim can be checked against the sources panel, and the sources panel
lists corpus products. Web text has different provenance and lower reliability,
so the prompt is told to attribute it separately and never to overwrite a corpus
value with a web value silently.

Search is gated rather than run on every query, because Tavily's free tier is
limited and most queries gain nothing from it. See :func:`should_search`.

    python src/tools.py --query "current price of COSTWAY countertop dishwasher"
"""

import argparse
import os
import re

from utils import REPO_ROOT

# Phrases that indicate the user wants information the corpus cannot hold:
# something current, live, or newer than the dataset snapshot.
_RECENCY_PATTERNS = re.compile(
    r"\b(current(ly)?|today|now|latest|newest|recent(ly)?|still (available|sold)|"
    r"in stock|out of stock|this year|20[2-9][0-9]|new(er)? (model|version)|"
    r"updated|discontinued|on sale|deal)\b",
    re.IGNORECASE,
)

# Asking about price specifically, which is the corpus's weakest field.
_PRICE_PATTERNS = re.compile(
    r"\b(price|cost|how much|cheap(er|est)?|expensive|afford|budget|\$)\b",
    re.IGNORECASE,
)

MAX_RESULTS = 3
SNIPPET_CHARS = 300

_DOTENV_LOADED = False


def _load_env():
    """Load ``.env`` once per process, lazily.

    Notes
    -----
    Deferred so importing this module never fails on a missing key. A missing
    Tavily key should degrade to "no web results", not break the pipeline.
    """
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env")
    _DOTENV_LOADED = True


def is_available():
    """Report whether web search is configured.

    Returns
    -------
    bool
        True if ``TAVILY_API_KEY`` is set and the client is importable.
    """
    _load_env()
    if not os.environ.get("TAVILY_API_KEY"):
        return False
    try:
        import tavily  # noqa: F401
    except ImportError:
        return False
    return True


def should_search(query, sources=()):
    """Decide whether a web search would add anything to this answer.

    Parameters
    ----------
    query : str
        The user's question.
    sources : sequence of dict, optional
        Retrieved products, each optionally carrying a ``price``. Used to detect
        the case where the user asked about price and the corpus has none.

    Returns
    -------
    tuple of (bool, str)
        Whether to search, and a short reason suitable for display.

    Notes
    -----
    Deterministic rather than model-decided. Letting the LLM choose would cost a
    second round trip against a daily quota of roughly 80 calls, to answer a
    question a regular expression settles reliably.

    Examples
    --------
    >>> should_search("what is the current price of a countertop dishwasher")[0]
    True
    >>> should_search("quiet dishwasher for a small apartment")[0]
    False
    """
    if _RECENCY_PATTERNS.search(query):
        return True, "the question asks about current information"

    asks_price = bool(_PRICE_PATTERNS.search(query))
    if asks_price and sources:
        missing = sum(
            1
            for s in sources
            if s.get("price") in (None, "") or s.get("price") != s.get("price")
        )
        if missing:
            return (
                True,
                f"{missing} of {len(sources)} retrieved products have no listed price",
            )

    return False, "the corpus can answer this without web results"


def web_search(query, max_results=MAX_RESULTS):
    """Search the web for current product information.

    Use this when the user asks about information that a fixed review corpus
    cannot contain: current or live pricing, present availability or stock,
    whether a product has been discontinued or replaced by a newer model, or
    recent news about a product. Do not use it for opinions about how a product
    performs, which the customer reviews already cover far better.

    Parameters
    ----------
    query : str
        Search query. Include the product name for best results.
    max_results : int, optional
        Number of results to return. Default is 3.

    Returns
    -------
    str
        Formatted results, or an explanatory message if search is unavailable
        or returns nothing. Never raises, so a tool failure degrades the answer
        rather than breaking the pipeline.
    """
    if not is_available():
        return "Web search unavailable: TAVILY_API_KEY is not set."

    try:
        from tavily import TavilyClient

        client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
        response = client.search(query, max_results=max_results)
    except Exception as exc:  # noqa: BLE001 - a tool failure must not break RAG
        return (
            f"Web search failed ({type(exc).__name__}). Answer from the corpus alone."
        )

    results = response.get("results", [])
    if not results:
        return "Web search returned no results."

    blocks = []
    for item in results:
        snippet = (item.get("content") or "").strip().replace("\n", " ")
        blocks.append(
            f"- {item.get('title', 'untitled')}\n"
            f"  {snippet[:SNIPPET_CHARS]}\n"
            f"  source: {item.get('url', '')}"
        )
    return "\n".join(blocks)


def search_block(query, sources=(), max_results=MAX_RESULTS):
    """Return a labelled web-results block for the prompt, or an empty string.

    Parameters
    ----------
    query : str
        The user's question.
    sources : sequence of dict, optional
        Retrieved products, passed to :func:`should_search`.
    max_results : int, optional
        Number of web results.

    Returns
    -------
    str
        A block beginning with a provenance header, or ``""`` when no search
        was warranted or possible.

    Notes
    -----
    The header exists so the model can attribute web claims separately from
    review claims. Without it, a web price could be presented as though it came
    from the corpus, and the sources panel would not support it.
    """
    wanted, _ = should_search(query, sources)
    if not wanted or not is_available():
        return ""

    results = web_search(query, max_results=max_results)
    if results.startswith(
        ("Web search unavailable", "Web search failed", "Web search returned no")
    ):
        return ""

    return (
        "WEB SEARCH RESULTS (live, from outside the review corpus):\n"
        "These are current but less reliable than the customer reviews above. "
        "Cite them as coming from the web, and say so when a web price differs "
        "from the listed price.\n\n" + results
    )


def main():
    """Run a web search from the command line."""
    parser = argparse.ArgumentParser(description="Tavily web search tool.")
    parser.add_argument("--query", required=True)
    parser.add_argument("--max-results", type=int, default=MAX_RESULTS)
    args = parser.parse_args()

    wanted, reason = should_search(args.query)
    print(f"  available    : {is_available()}")
    print(f"  should_search: {wanted}  ({reason})")
    print()
    print(web_search(args.query, max_results=args.max_results))


if __name__ == "__main__":
    main()
