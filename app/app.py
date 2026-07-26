"""Streamlit app for the Amazon product retrieval system.

Milestone 1 scope: BM25 and semantic search side by side, no LLM. A hybrid mode
is added in Milestone 2.

Run from the repo root:

    streamlit run app/app.py

Both indexes must be built first:

    python src/download_data.py && python src/bm25.py && python src/semantic.py
"""

import sys
from pathlib import Path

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
from semantic import SemanticSearch  # noqa: E402
from utils import DATA_DIR, PRODUCTS_FILE, read_manifest  # noqa: E402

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
        Retriever used, ``"BM25"`` or ``"Semantic"``.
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

    with st.sidebar:
        st.header("Search settings")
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
        "Search query", placeholder="portable ice maker for a small kitchen"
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


if __name__ == "__main__":
    main()
