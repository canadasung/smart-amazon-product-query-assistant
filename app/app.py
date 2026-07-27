"""Streamlit app for the Amazon product retrieval and RAG system.

Two tabs:

``Search (retrieval only)``
    Milestone 1. Ranked products from BM25, semantic, or hybrid retrieval, with
    category and price filters. No LLM involved.

``RAG (ask a question)``
    Milestone 2. The retriever finds candidates, then a model reads their
    reviews and applies constraints retrieval cannot enforce, such as price or
    platform. The answer appears above the exact sources it was given.

Generation is gated behind a form submit. Streamlit runs the body of every tab
on every interaction, so an ungated LLM call would fire whenever any widget
changed and exhaust the daily API budget within minutes.

Run from the repo root:

    streamlit run app/app.py

The corpus and both indexes must exist first:

    python src/download_data.py && python src/bm25.py && python src/semantic.py

The RAG tab additionally needs GROQ_API_KEY in .env (see .env.example), or a
local model selected from the Model dropdown.
"""

import logging
import os
import sys
from pathlib import Path

# PyArrow's default mimalloc allocator segfaults in `mi_thread_init` when an
# Arrow compute kernel first runs on a Streamlit ScriptRunner thread, which is
# where every query executes. Verified: without this the app dies with
# SIGSEGV on the first search; with it, searches complete normally.
#
# Must be set before pyarrow is imported, so it precedes every other import.
os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")


# Streamlit's file watcher walks every loaded module looking for local sources,
# calling hasattr(m, "__path__") on each. `transformers` resolves attributes
# lazily, so that innocuous check imports its vision submodules (vitmatte,
# vitpose, yolos, zoedepth), which require torchvision. We do not install
# torchvision because MiniLM is text-only, so each check fails and Streamlit
# logs a full traceback: 95 of them per session.
#
# The failure is harmless (Streamlit catches it) and the modules are unrelated
# to this project, so the noise is suppressed rather than a large unused
# dependency installed. Hot reload keeps working.
#
# A filter is used rather than setLevel because streamlit.logger.get_logger()
# calls setLevel() when it registers a logger, which would overwrite ours
# depending on import order. Filters are not reset that way.
class _DropModulePathWarnings(logging.Filter):
    """Drop the watcher's 'Examining the path of X raised:' tracebacks."""

    def filter(self, record):
        """Return False for the watcher's module-path warnings."""
        return "Examining the path of" not in str(record.msg)


logging.getLogger("streamlit.watcher.local_sources_watcher").addFilter(
    _DropModulePathWarnings()
)

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# `faiss` is imported for its side effect, not its API: it must initialize before
# torch or the process aborts with "OMP: Error #15" (docs/design-decisions.md
# section 9). Its position within this sorted block is irrelevant, since nothing
# else here loads torch, but the import itself must stay. Do not delete it as
# unused, and do not add a module-level torch import to this file.
import duckdb  # noqa: E402
import faiss  # noqa: F401,E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from bm25 import BM25Search  # noqa: E402
from hybrid import HybridSearch  # noqa: E402
from prompts import PROMPTS  # noqa: E402
from rag_pipeline import RAGPipeline  # noqa: E402
from semantic import SemanticSearch  # noqa: E402
from tools import is_available as web_search_available  # noqa: E402
from tools import should_search  # noqa: E402
from utils import (  # noqa: E402
    DATA_DIR,
    LLM_COMPARISON_MODEL,
    LLM_LOCAL_MODEL,
    LLM_MODEL,
    PRODUCTS_FILE,
    read_manifest,
)

FEEDBACK_FILE = DATA_DIR / "feedback.csv"

# Retrieval happens before filtering, so pull extra candidates to survive it.
OVERSAMPLE = 30

st.set_page_config(page_title="Amazon Product Search", layout="wide")


# --- loading ---------------------------------------------------------------


@st.cache_data(show_spinner=False)
def load_metadata():
    """Load the lightweight product columns used for display and filtering.

    Returns
    -------
    pandas.DataFrame
        One row per product. Excludes the nested review lists, which account for
        73 percent of the corpus file and are fetched on demand instead.
    """
    return pd.read_parquet(
        PRODUCTS_FILE,
        columns=[
            "parent_asin",
            "product_title",
            "source_category",
            "store",
            "price",
            "avg_rating",
            "n_reviews",
        ],
    )


@st.cache_resource(show_spinner=False)
def load_bm25():
    """Load the BM25 retriever, rebuilding its index from the tokenized corpus.

    Returns
    -------
    BM25Search
        A ready-to-search index.
    """
    return BM25Search.load()


@st.cache_resource(show_spinner=False)
def load_hybrid(method, alpha):
    """Load the hybrid retriever, reusing the two cached sub-retrievers.

    Parameters
    ----------
    method : {"rrf", "weighted"}
        Fusion strategy.
    alpha : float
        BM25 weight, used only by the weighted method.

    Returns
    -------
    HybridSearch
        A ready-to-search retriever.
    """
    return HybridSearch(load_bm25(), load_semantic(), method=method, alpha=alpha)


@st.cache_resource(show_spinner=False)
def load_semantic():
    """Load the FAISS semantic retriever.

    Returns
    -------
    SemanticSearch
        A ready-to-search index.
    """
    return SemanticSearch.load()


@st.cache_resource(show_spinner=False)
def load_rag_pipeline(retriever_name, model, prompt_name, use_web_search=False):
    """Build a RAG pipeline, reusing the already-cached retrievers.

    Parameters
    ----------
    retriever_name : {"bm25", "semantic", "hybrid"}
        Which retriever feeds the pipeline.
    model : str
        Model identifier, as for ``llm.get_llm``.
    prompt_name : str
        Prompt variant name.
    use_web_search : bool, optional
        Append live web results when the query asks for current information.

    Returns
    -------
    rag_pipeline.RAGPipeline
        A ready pipeline.

    Notes
    -----
    Constructs the retriever from the cached loaders rather than calling
    ``RAGPipeline.load``, which would build a second copy of the BM25 index.
    That index costs 4.1 GB of RAM, so duplicating it is not affordable.
    """
    retrievers = {
        "bm25": load_bm25,
        "semantic": load_semantic,
        "hybrid": lambda: load_hybrid("rrf", 0.5),
    }
    return RAGPipeline(
        retrievers[retriever_name](),
        llm=None,
        prompt=prompt_name,
        model_name=model,
        retriever_name=retriever_name,
        use_web_search=use_web_search,
    )


@st.cache_data(show_spinner=False)
def fetch_documents(asins):
    """Fetch full document text for a handful of products.

    Parameters
    ----------
    asins : tuple of str
        Product ids to look up. A tuple, so Streamlit can hash it for caching.

    Returns
    -------
    dict of str to str
        ``parent_asin`` mapped to its document text.

    Notes
    -----
    Queried on demand rather than held in memory. The document text column is
    296 MB; a targeted lookup for the displayed results costs about 0.6 seconds.
    """
    if not asins:
        return {}
    quoted = ",".join(f"'{a}'" for a in asins)
    rows = duckdb.execute(
        f"SELECT parent_asin, doc_text FROM read_parquet('{PRODUCTS_FILE}') "
        f"WHERE parent_asin IN ({quoted})"
    ).fetchall()
    return dict(rows)


def extract_reviews(doc_text, limit=2, chars=200):
    """Pull the leading review snippets out of a built document.

    Parameters
    ----------
    doc_text : str
        Document text produced by ``build_document``.
    limit : int, optional
        Number of review lines to return. Default is 2.
    chars : int, optional
        Truncate each review to this many characters. Default is 200.

    Returns
    -------
    list of str
        Review snippets, most helpful first.
    """
    if not doc_text or "\nReviews:\n" not in doc_text:
        return []
    block = doc_text.split("\nReviews:\n", 1)[1]
    lines = [ln.lstrip("- ").strip() for ln in block.split("\n- ") if ln.strip()]
    return [ln[:chars] + ("..." if len(ln) > chars else "") for ln in lines[:limit]]


def record_feedback(query, mode, asin, verdict):
    """Append one relevance judgement to a local CSV.

    Parameters
    ----------
    query : str
        The query that produced the result.
    mode : str
        Retriever used: ``"BM25"``, ``"Semantic"``, or ``"Hybrid"``.
    asin : str
        Product judged.
    verdict : str
        ``"relevant"`` or ``"not relevant"``.
    """
    row = pd.DataFrame(
        [
            {
                "timestamp": pd.Timestamp.now().isoformat(timespec="seconds"),
                "query": query,
                "mode": mode,
                "parent_asin": asin,
                "verdict": verdict,
            }
        ]
    )
    FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
    row.to_csv(FEEDBACK_FILE, mode="a", header=not FEEDBACK_FILE.exists(), index=False)


# --- rendering -------------------------------------------------------------


def render_result(rank, row, mode, query, documents):
    """Render one search result.

    Parameters
    ----------
    rank : int
        1-based position in the result list.
    row : pandas.Series
        Metadata for the product, including its ``score``.
    mode : str
        Retriever used, shown alongside the score.
    query : str
        The active query, recorded with any feedback.
    documents : dict of str to str
        Document text keyed by ``parent_asin``.
    """
    asin = row["parent_asin"]
    title = row["product_title"] or "(no title)"

    with st.container(border=True):
        left, right = st.columns([5, 1])

        with left:
            st.markdown(f"**{rank}. {title}**")

            bits = [f"`{row['source_category']}`"]
            if pd.notna(row["avg_rating"]):
                stars = "★" * int(round(row["avg_rating"]))
                bits.append(f"{stars} {row['avg_rating']:.1f} / 5")
            if pd.notna(row["price"]):
                bits.append(f"${row['price']:,.2f}")
            bits.append(f"{int(row['n_reviews']):,} reviews")
            if row["store"]:
                bits.append(str(row["store"]))
            st.caption("  |  ".join(bits))

            for snippet in extract_reviews(documents.get(asin, "")):
                st.caption(snippet)

        with right:
            # BM25 scores are unbounded and corpus-relative; cosine is [-1, 1].
            # Labelled with the retriever so the two are never compared directly.
            label = {"BM25": "BM25", "Semantic": "cosine"}.get(mode, "fused")
            digits = 5 if mode == "Hybrid" else 3
            st.metric(label, f"{row['score']:.{digits}f}")
            yes, no = st.columns(2)
            if yes.button("Yes", key=f"y{rank}{asin}", help="Relevant"):
                record_feedback(query, mode, asin, "relevant")
                st.toast("Recorded")
            if no.button("No", key=f"n{rank}{asin}", help="Not relevant"):
                record_feedback(query, mode, asin, "not relevant")
                st.toast("Recorded")

        st.caption(f"ASIN {asin}")


# --- tabs ------------------------------------------------------------------


def render_rag_tab():
    """Render the RAG tab: a generated answer above its sources.

    Notes
    -----
    Generation is gated behind a form submit rather than running on every
    rerun. Streamlit executes the body of *every* tab on *every* interaction,
    so an ungated call would fire the LLM whenever the user touched a widget or
    switched tabs. Groq's free tier allows roughly 80 calls per day at our
    context sizes, so that would exhaust the budget in minutes.

    The result is kept in ``st.session_state`` so switching tabs redisplays the
    answer instead of regenerating it.
    """
    st.caption(
        "Retrieval finds candidate products. The model then reads their reviews "
        "and applies constraints such as price or platform, which retrieval "
        "alone cannot enforce."
    )

    with st.form("rag_form"):
        question = st.text_input(
            "Ask about products",
            placeholder="e.g.// co-op switch game for me and my 8 year old under 40 dollars",
        )
        left, middle, right = st.columns(3)
        retriever_name = left.selectbox(
            "Retriever",
            ["hybrid", "semantic", "bm25"],
            help="Hybrid fuses the other two and is the usual default.",
        )
        model = middle.selectbox(
            "Model",
            [LLM_MODEL, LLM_COMPARISON_MODEL, LLM_LOCAL_MODEL],
            help=(
                "The two Groq models share one key. The ollama: model runs "
                "locally with no quota, but is slower and less reliably grounded."
            ),
        )
        prompt_name = right.selectbox(
            "Prompt",
            list(PROMPTS),
            help=(
                "baseline is a lightly-steered control. grounded forbids "
                "guessing missing values. concise constrains output shape."
            ),
        )
        k = st.slider("Products in context", 3, 10, 5)

        available = web_search_available()
        use_web = st.checkbox(
            "Add live web search when the question needs it",
            value=False,
            disabled=not available,
            help=(
                "The corpus is a fixed 2023 snapshot, so it cannot answer "
                "questions about current price or availability. When enabled, "
                "Tavily is queried only if the question asks for something live, "
                "or asks about price when the retrieved products have none. "
                "Web results appear in a separate labelled block so they stay "
                "distinguishable from review evidence."
                if available
                else "Set TAVILY_API_KEY in .env to enable this."
            ),
        )
        if use_web and question.strip():
            wanted, reason = should_search(question)
            st.caption(
                f"For this question: **{'will search' if wanted else 'will not search'}** "
                f"({reason})."
            )

        submitted = st.form_submit_button("Generate answer", type="primary")

    if submitted and question.strip():
        try:
            with st.spinner("Retrieving, then generating..."):
                pipeline = load_rag_pipeline(
                    retriever_name, model, prompt_name, use_web
                )
                st.session_state["rag_result"] = pipeline.answer(question, k=k)
        except RuntimeError as exc:
            st.error(str(exc))
            return
        except Exception as exc:  # noqa: BLE001 - surface any provider failure
            # Clear the previous answer, otherwise a stale result stays on screen
            # looking like it came from the run that just failed.
            st.session_state.pop("rag_result", None)
            st.error(
                f"Generation failed: {type(exc).__name__}: {exc}\n\n"
                "Check the LLM layer independently with `python src/llm.py --all`."
            )
            return

    result = st.session_state.get("rag_result")
    if result is None:
        st.info(
            "Ask a question above. Queries with constraints show the difference "
            "best, since retrieval cannot enforce them but the model can."
        )
        return

    st.subheader("Answer")
    st.markdown(result.answer)

    # Refused before the model was called, so there is no generation to caption
    # and no sources to list. Showing the score makes the decision auditable
    # rather than looking like the model simply declined.
    if result.scope_reason:
        st.caption(
            f"{result.retriever} retriever  |  no model call  |  "
            f"out of scope: {result.scope_reason}"
        )
        return

    provenance = (
        "corpus reviews + live web search"
        if result.used_web_search
        else "corpus reviews only"
    )
    st.caption(
        f"{result.retriever} retriever  |  {result.model}  |  "
        f"{result.prompt} prompt  |  {provenance}  |  "
        f"~{result.context_chars // 4:,} token context  |  "
        f"retrieval {result.retrieval_s}s, generation {result.generation_s}s"
    )
    if result.used_web_search:
        st.info(
            "This answer includes live web results, which are **not** in the "
            "Sources below. Claims attributed to the web cannot be checked "
            "against the corpus."
        )

    st.divider()
    st.subheader(f"Sources ({len(result.sources)} products given to the model)")
    st.caption(
        "Everything the model was allowed to use. Any product not listed here "
        "would be a fabrication."
    )
    for rank, source in enumerate(result.sources, start=1):
        bits = [f"`{source['source_category']}`"]
        if pd.notna(source["avg_rating"]):
            bits.append(f"{source['avg_rating']:.1f} / 5")
        bits.append(
            f"${source['price']:,.2f}"
            if pd.notna(source["price"])
            else "price not listed"
        )
        bits.append(f"score {source['score']:.3f}")
        with st.container(border=True):
            st.markdown(f"**{rank}. {source['product_title']}**")
            st.caption("  |  ".join(bits) + f"  |  ASIN {source['parent_asin']}")


def render_search_tab(metadata, all_categories):
    """Render the Milestone 1 search tab: ranked products, no LLM.

    Parameters
    ----------
    metadata : pandas.DataFrame
        Lightweight product metadata.
    all_categories : list of str
        Categories present in the corpus.
    """
    # Streamlit renders every tab's body on every run, and the sidebar is global,
    # so these controls stay visible while the RAG tab is active. Label the scope
    # rather than let them look like they apply to both.
    with st.sidebar:
        st.header("Search tab settings")
        st.caption(
            "These affect the Search tab only. The RAG tab has its own controls."
        )
        mode = st.radio(
            "Retriever",
            ["BM25", "Semantic", "Hybrid"],
            help=(
                "BM25 matches words. Semantic matches meaning. Hybrid fuses "
                "both, favouring documents they agree on."
            ),
        )

        fusion, alpha = "rrf", 0.5
        if mode == "Hybrid":
            fusion = st.selectbox(
                "Fusion",
                ["rrf", "weighted"],
                help=(
                    "RRF uses ranks only, so the two score scales never have to "
                    "be reconciled. Weighted min-max normalizes both, keeping "
                    "score magnitude but exposed to outliers."
                ),
            )
            if fusion == "weighted":
                alpha = st.slider(
                    "BM25 weight",
                    0.0,
                    1.0,
                    0.5,
                    0.05,
                    help="0 is pure semantic, 1 is pure BM25.",
                )

        top_k = st.slider("Results", 1, 20, 5)

        st.divider()
        st.subheader("Filters")
        categories = st.multiselect("Category", all_categories, default=all_categories)
        max_price = st.number_input(
            "Max price (0 for no limit)", min_value=0.0, value=0.0, step=25.0
        )
        include_unpriced = st.checkbox(
            "Include products with no listed price",
            value=True,
            help="Price is missing for about half of all products.",
        )

        st.divider()
        st.caption(
            "Filters apply after retrieval, so heavy filtering can return fewer "
            f"results than requested. Retrieval pulls {OVERSAMPLE}x candidates "
            "first to compensate."
        )

    query = st.text_input(
        "Search query", placeholder="e.g.// portable ice maker for a small kitchen"
    )

    if not query.strip():
        st.info(
            "Enter a query above. Try the same query in both modes: "
            "`stainless steel refrigerator water filter` shows BM25 matching the "
            "words while missing the meaning."
        )
        return

    try:
        with st.spinner(f"Loading the {mode} index (first run takes a moment)..."):
            if mode == "BM25":
                retriever = load_bm25()
            elif mode == "Semantic":
                retriever = load_semantic()
            else:
                retriever = load_hybrid(fusion, alpha)
    except RuntimeError as exc:
        st.error(
            f"{exc}\n\nRebuild the index:\n\n```bash\npython src/bm25.py\n"
            "python src/semantic.py\n```"
        )
        st.stop()
    except FileNotFoundError:
        script = "bm25" if mode == "BM25" else "semantic"  # hybrid needs both
        st.error(
            f"The {mode} index has not been built. Run:\n\n"
            f"```bash\npython src/{script}.py\n```"
        )
        st.stop()

    hits = retriever.search(query, k=top_k * OVERSAMPLE)
    if not hits:
        st.warning(
            "That query has no searchable terms left after preprocessing. "
            "Stopwords and single characters are removed."
        )
        return

    scores = dict(hits)
    results = metadata[metadata["parent_asin"].isin(scores)].copy()
    results["score"] = results["parent_asin"].map(scores)

    results = results[results["source_category"].isin(categories)]
    if max_price > 0:
        priced = results["price"].notna() & (results["price"] <= max_price)
        results = results[priced | (results["price"].isna() & include_unpriced)]
    elif not include_unpriced:
        results = results[results["price"].notna()]

    results = results.sort_values("score", ascending=False).head(top_k)

    if results.empty:
        st.warning("No results survived the filters. Try relaxing them.")
        return

    st.subheader(f"Top {len(results)} for {query!r}")
    documents = fetch_documents(tuple(results["parent_asin"]))
    for rank, (_, row) in enumerate(results.iterrows(), start=1):
        render_result(rank, row, mode, query, documents)


# --- app -------------------------------------------------------------------


def main():
    """Run the Streamlit app."""
    st.title("Amazon Product Search")

    manifest = read_manifest()
    if manifest is None or not PRODUCTS_FILE.exists():
        st.error(
            "No corpus found. Build it first:\n\n"
            "```bash\npython src/download_data.py\n"
            "python src/bm25.py\npython src/semantic.py\n```"
        )
        st.stop()

    st.caption(
        f"{manifest['n_products']:,} products from "
        f"{manifest['n_reviews']:,} reviews  |  "
        f"{', '.join(c.replace('_', ' ') for c in manifest['categories'])}"
    )

    metadata = load_metadata()
    all_categories = sorted(metadata["source_category"].unique())

    search_tab, rag_tab = st.tabs(["Search (retrieval only)", "RAG (ask a question)"])
    with search_tab:
        render_search_tab(metadata, all_categories)
    with rag_tab:
        render_rag_tab()


if __name__ == "__main__":
    main()
