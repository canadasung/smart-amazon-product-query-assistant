"""Download and prepare the Amazon Appliances data for retrieval.

Produces four Parquet files. Nothing is pickled, so every artifact is
inspectable with DuckDB and safe to load.

    data/raw/Appliances_reviews_raw.parquet    one row per review
    data/raw/Appliances_meta_raw.parquet       one row per product
    data/processed/Appliances_merged.parquet   review-grain, metadata joined on
    data/processed/Appliances_products.parquet product-grain, plus doc_text

``doc_text`` is the retrieval corpus. BM25 and semantic search both read it from
the products file, which guarantees they index byte-identical text.

Run from the repo root:

    python src/download_data.py
"""

import argparse

import duckdb
import pandas as pd
import pyarrow.parquet as pq

from utils import (
    CATEGORY,
    PROCESSED_DATA_DIR,
    PRODUCTS_FILE,
    RAW_DATA_DIR,
)

BASE_URL = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw"
REVIEWS_URL = f"{BASE_URL}/review_categories/{CATEGORY}.jsonl.gz"
META_URL = f"{BASE_URL}/meta_categories/meta_{CATEGORY}.jsonl.gz"

REVIEWS_RAW = RAW_DATA_DIR / f"{CATEGORY}_reviews_raw.parquet"
META_RAW = RAW_DATA_DIR / f"{CATEGORY}_meta_raw.parquet"
MERGED_FILE = PROCESSED_DATA_DIR / f"{CATEGORY}_merged.parquet"


def resolve_source(stem, url):
    """Return a local raw file if present, otherwise the remote URL.

    Parameters
    ----------
    stem : str
        Filename without extension, for example ``"Appliances"``.
    url : str
        Remote fallback, used when no local copy exists.

    Returns
    -------
    str
        A path or URL that DuckDB's ``read_json_auto`` can read. Both ``.jsonl``
        and ``.jsonl.gz`` are read transparently.

    Notes
    -----
    Preferring the local file avoids re-downloading roughly 1 GB. Gzip is not
    seekable, so DuckDB must fetch a remote ``.gz`` in full before querying it.
    """
    for ext in (".jsonl", ".jsonl.gz"):
        candidate = RAW_DATA_DIR / f"{stem}{ext}"
        if candidate.exists():
            return str(candidate)
    return url


def _field(label, value):
    """Format one ``Label: value`` line, or an empty string if value is missing.

    Parameters
    ----------
    label : str
        Field name to display.
    value : object
        Field value. ``None``, NaN, and empty strings are treated as missing.

    Returns
    -------
    str
        ``"Label: value\\n"``, or ``""`` when the value is missing.

    Notes
    -----
    Skipping missing fields keeps the literal token ``nan`` out of the corpus.
    ``price`` is null for about half of all products, so formatting it
    unconditionally would put ``Price: nan`` into half the documents, where it
    becomes a searchable BM25 term and misleads the LLM in Milestone 2.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).strip()
    return f"{label}: {text}\n" if text else ""


def build_document(product, max_reviews=20, min_len=30, max_chars=None):
    """Construct a structured text document representing a single product.

    Parameters
    ----------
    product : dict
        Product record with keys ``product_title``, ``main_category``, ``store``,
        ``price``, ``avg_rating``, ``reviews``, ``review_titles``, and
        ``helpful_votes``.
    max_reviews : int, optional
        Maximum number of reviews to include. Default is 20.
    min_len : int, optional
        Minimum character length for a review to be included. Default is 30.
    max_chars : int or None, optional
        Truncate each review to this many characters. ``None`` means no
        truncation.

    Returns
    -------
    str
        Formatted document text, used as the retrieval corpus entry.

    Notes
    -----
    Reviews are sorted by helpful votes descending, deduplicated, and short ones
    dropped. Missing metadata fields are omitted rather than rendered as ``nan``.

    The product title is emitted once. It was previously interpolated twice,
    which doubled its BM25 term frequency and consumed roughly a quarter of the
    256-token window that ``all-MiniLM-L6-v2`` reads. Repeat it deliberately if
    title boosting is wanted.
    """
    reviews = product["reviews"]
    review_titles = product["review_titles"]
    helpful_votes = product["helpful_votes"]

    combined = sorted(
        zip(helpful_votes, review_titles, reviews),
        key=lambda x: x[0] if x[0] is not None else 0,
        reverse=True,
    )

    review_lines = []
    seen = set()
    for vote, title, review in combined:
        if not review or len(review) < min_len:
            continue

        review = review[:max_chars]

        if review not in seen:
            seen.add(review)
            review_lines.append(f"- ({vote} votes) {title}: {review}")

        if len(review_lines) >= max_reviews:
            break

    header = (
        _field("Title", product.get("product_title"))
        + _field("Category", product.get("main_category"))
        + _field("Store", product.get("store"))
        + _field("Price", product.get("price"))
        + _field("Average Rating", product.get("avg_rating"))
    )

    return f"{header}\nReviews:\n" + "\n".join(review_lines)


def download_data(force=False):
    """Run the full ETL, writing four Parquet files.

    Parameters
    ----------
    force : bool, optional
        Rebuild every stage even when its output already exists. Default is
        False, which skips completed stages.

    Returns
    -------
    None
        Writes to ``data/raw/`` and ``data/processed/``.

    Notes
    -----
    DuckDB streams the raw JSONL rather than loading it, so peak memory stays
    well below the roughly 1 GB input size.
    """
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()

    reviews_src = resolve_source(CATEGORY, REVIEWS_URL)
    meta_src = resolve_source(f"meta_{CATEGORY}", META_URL)

    if force or not REVIEWS_RAW.exists():
        print(f"Extracting review data from {reviews_src}")
        con.execute(f"""
            COPY (
                SELECT rating, title, text, parent_asin, helpful_vote
                FROM read_json_auto('{reviews_src}')
            ) TO '{REVIEWS_RAW}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """)
    else:
        print(f"Review data ready: {REVIEWS_RAW.name}")

    if force or not META_RAW.exists():
        print(f"Extracting meta data from {meta_src}")
        con.execute(f"""
            COPY (
                SELECT * EXCLUDE (images, videos)
                FROM read_json_auto('{meta_src}', union_by_name=true)
            ) TO '{META_RAW}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """)
    else:
        print(f"Meta data ready: {META_RAW.name}")

    if force or not MERGED_FILE.exists():
        print("Merging reviews with metadata")
        con.execute(f"""
            COPY (
                SELECT r.*, m.title AS product_title, m.price,
                       m.average_rating, m.main_category, m.store
                FROM read_parquet('{REVIEWS_RAW}') r
                LEFT JOIN read_parquet('{META_RAW}') m USING (parent_asin)
            ) TO '{MERGED_FILE}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """)
    else:
        print(f"Merged data ready: {MERGED_FILE.name}")

    # Rebuild when the file predates doc_text, not only when it is absent, so an
    # older products file left over from a previous run is upgraded in place.
    products_stale = PRODUCTS_FILE.exists() and (
        "doc_text" not in pq.read_schema(PRODUCTS_FILE).names
    )
    if products_stale:
        print(f"{PRODUCTS_FILE.name} has no doc_text column, rebuilding it")

    if force or not PRODUCTS_FILE.exists() or products_stale:
        print("Grouping reviews by product")
        products = con.execute(f"""
            SELECT
                parent_asin,
                ANY_VALUE(product_title)  AS product_title,
                ANY_VALUE(main_category)  AS main_category,
                ANY_VALUE(store)          AS store,
                ANY_VALUE(price)          AS price,
                ANY_VALUE(average_rating) AS avg_rating,
                LIST(text)                AS reviews,
                LIST(title)               AS review_titles,
                LIST(helpful_vote)        AS helpful_votes
            FROM read_parquet('{MERGED_FILE}')
            GROUP BY parent_asin
        """).df()

        print(f"Building documents for {len(products):,} products")
        products["doc_text"] = [build_document(p) for p in products.to_dict("records")]

        products.to_parquet(PRODUCTS_FILE, compression="zstd", index=False)
        print(f"Wrote {PRODUCTS_FILE.name} with doc_text")
    else:
        print(f"Products data ready: {PRODUCTS_FILE.name}")

    print("\nDone. Build the BM25 index with: python src/bm25.py")


def main():
    """Parse arguments and run the ETL."""
    parser = argparse.ArgumentParser(description="Prepare Amazon Appliances data.")
    parser.add_argument(
        "--force", action="store_true", help="rebuild stages even if outputs exist"
    )
    download_data(force=parser.parse_args().force)


if __name__ == "__main__":
    main()
