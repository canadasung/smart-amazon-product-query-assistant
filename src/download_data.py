"""Download and prepare Amazon Reviews 2023 data for retrieval.

Builds one combined corpus from any number of categories. Per-category work is
cached, so adding a category re-downloads and re-merges only the new one; the
combined stage always rebuilds because its contents depend on the full list.

    data/raw/{cat}.jsonl.gz                downloaded, kept compressed
    data/raw/meta_{cat}.jsonl.gz
    data/raw/{cat}_reviews_raw.parquet     column-pruned
    data/raw/{cat}_meta_raw.parquet
    data/processed/{cat}_merged.parquet    review grain, metadata joined on

    data/processed/products.parquet        combined, one row per product
    data/processed/corpus_manifest.json    which categories are in the corpus

``doc_text`` in products.parquet is the retrieval corpus. BM25 and semantic
search both read it from there, which guarantees they index identical text.
Nothing is pickled.

Run from the repo root:

    python src/download_data.py                                    # default categories
    python src/download_data.py --categories Appliances            # one only
    python src/download_data.py --categories Software Video_Games  # swap
    python src/download_data.py --limit 5000                       # fast smoke test
"""

import argparse
import shutil
import time
import urllib.request

import duckdb
import pandas as pd
import pyarrow.parquet as pq

from utils import (
    CATEGORIES,
    PROCESSED_DATA_DIR,
    PRODUCTS_FILE,
    RAW_DATA_DIR,
    format_duration,
    merged_parquet,
    meta_jsonl,
    meta_parquet,
    meta_url,
    reviews_jsonl,
    reviews_parquet,
    reviews_url,
    validate_categories,
    write_manifest,
)

# Review columns pulled from the raw JSONL. Named once because both the review
# extract and the merged join (which does SELECT r.*) must be invalidated when
# this list changes, otherwise merged silently keeps an older column set.
REVIEW_COLUMNS = (
    "rating",
    "title",
    "text",
    "parent_asin",
    "helpful_vote",
    "timestamp",
    "verified_purchase",
)

# A document below this length carries no reviews and barely any metadata, so it
# cannot realistically be retrieved. Used by validate_corpus as a floor.
MIN_DOC_CHARS = 40

# Rendered values that mean "absent" despite arriving as ordinary strings. Amazon
# metadata contains all of these as literal store names and prices.
_MISSING_STRINGS = frozenset(["nan", "none", "null", "n/a", "na"])


def download(url, dest, force=False):
    """Download a URL to a local path, skipping if already present.

    Parameters
    ----------
    url : str
        Source URL.
    dest : pathlib.Path
        Destination file.
    force : bool, optional
        Re-download even when `dest` exists. Default is False.

    Returns
    -------
    pathlib.Path
        The destination path.

    Notes
    -----
    Downloads to a ``.part`` file and renames on success, so an interrupted
    transfer cannot leave a truncated file that the skip-if-exists check would
    later accept as complete.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        print(f"    cached  {dest.name} ({dest.stat().st_size / 1e6:.0f} MB)")
        return dest

    part = dest.with_suffix(dest.suffix + ".part")
    print(f"    getting {dest.name} ...", end="", flush=True)
    with urllib.request.urlopen(url) as response, open(part, "wb") as handle:
        shutil.copyfileobj(response, handle)
    part.rename(dest)
    print(f" {dest.stat().st_size / 1e6:.0f} MB")
    return dest


def _needs_build(path, required_columns=(), required_types=None, force=False):
    """Decide whether a cached Parquet stage must be rebuilt.

    Parameters
    ----------
    path : pathlib.Path
        Candidate cached file.
    required_columns : sequence of str, optional
        Columns the file must contain to be considered current.
    required_types : dict of str to str, optional
        Column name to expected Arrow type string. A column of the wrong type
        invalidates the cache just as a missing one does.
    force : bool, optional
        Rebuild regardless. Default is False.

    Returns
    -------
    bool
        True if the stage should run.

    Notes
    -----
    Checking the schema rather than mere existence means a file written by an
    older version of this script is upgraded rather than silently reused. Types
    matter as well as names: `price` was once written as a string, which broke
    numeric filtering without changing any column name.
    """
    if force or not path.exists():
        return True
    if not required_columns and not required_types:
        return False

    schema = pq.read_schema(path)
    missing = set(required_columns) - set(schema.names)
    if missing:
        print(f"    {path.name} missing {sorted(missing)}, rebuilding")
        return True

    for column, expected in (required_types or {}).items():
        if column in schema.names and not str(schema.field(column).type).startswith(
            expected
        ):
            print(
                f"    {path.name} has {column}={schema.field(column).type}, "
                f"expected {expected}, rebuilding"
            )
            return True
    return False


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

    Missing-ness is also checked on the rendered string, not only on the Python
    type. Three Video Games products carry the literal string ``"nan"`` as their
    store name, which a float-only NaN check cannot catch.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).strip()
    if text.lower() in _MISSING_STRINGS:
        return ""
    return f"{label}: {text}\n" if text else ""


def build_document(product, max_reviews=20, min_len=30, max_chars=None):
    """Construct a structured text document representing a single product.

    Parameters
    ----------
    product : dict
        Product record with keys ``product_title``, ``source_category``,
        ``main_category``, ``store``, ``price``, ``avg_rating``, ``reviews``,
        ``review_titles``, and ``helpful_votes``.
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

    The sort is deterministic: ties break on title then text, so the same
    product always produces the same document regardless of the order the
    database returned its reviews in. The corpus fingerprint depends on this.

    ``source_category`` is the dataset file the product came from, which is the
    only reliable category label. Amazon's own ``main_category`` disagrees for
    73 percent of products in the Appliances file, so it is emitted as a
    separate, softer "Department" hint.

    The product title is emitted once. It was previously interpolated twice,
    which doubled its BM25 term frequency and consumed roughly a quarter of the
    256-token window that ``all-MiniLM-L6-v2`` reads. Repeat it deliberately if
    title boosting is wanted.
    """
    # strict=True: the three lists come from LIST() aggregates over one GROUP BY,
    # so they must be the same length. Without it a mismatch would silently drop
    # reviews instead of raising.
    #
    # The key is a total order, so the output cannot depend on the order DuckDB's
    # LIST() aggregate happened to return. LIST() gives no ordering guarantee and
    # Python's sort is stable, so sorting on votes alone left tied reviews in
    # whatever order they arrived. Ties are the common case, not an edge case:
    # 80.8 percent of reviews have zero or null helpful votes, and 14,135
    # products carry more than max_reviews, so the cut has to choose between
    # them. Rebuilding the corpus then produced different documents from
    # identical inputs, which changed the fingerprint and forced a 40-minute
    # re-embed for no real change. It also meant a fresh clone built a different
    # corpus than this machine.
    combined = sorted(
        zip(
            product["helpful_votes"],
            product["review_titles"],
            product["reviews"],
            strict=True,
        ),
        key=lambda x: (-(x[0] or 0), x[1] or "", x[2] or ""),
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
        + _field("Category", str(product.get("source_category", "")).replace("_", " "))
        + _field("Department", product.get("main_category"))
        + _field("Store", product.get("store"))
        + _field("Price", product.get("price"))
        + _field("Average Rating", product.get("avg_rating"))
    )

    return f"{header}\nReviews:\n" + "\n".join(review_lines)


def prepare_category(con, category, force=False):
    """Download and merge one category, returning its merged Parquet path.

    Parameters
    ----------
    con : duckdb.DuckDBPyConnection
        Open DuckDB connection.
    category : str
        Dataset category name.
    force : bool, optional
        Rebuild each stage even when its output exists. Default is False.

    Returns
    -------
    pathlib.Path
        Path to the category's review-grain merged Parquet.

    Notes
    -----
    Reads the compressed JSONL directly. DuckDB decompresses gzip transparently,
    so there is no reason to keep an uncompressed copy on disk.
    """
    print(f"  [{category}]")
    rev_gz = download(reviews_url(category), reviews_jsonl(category), force)
    meta_gz = download(meta_url(category), meta_jsonl(category), force)

    if _needs_build(reviews_parquet(category), REVIEW_COLUMNS, force):
        print("    extracting review columns")
        con.execute(f"""
            COPY (
                SELECT {", ".join(REVIEW_COLUMNS)}
                FROM read_json_auto('{rev_gz}')
            ) TO '{reviews_parquet(category)}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """)

    if _needs_build(meta_parquet(category), ("parent_asin", "title", "price"), force):
        print("    extracting meta columns")
        con.execute(f"""
            COPY (
                SELECT * EXCLUDE (images, videos)
                FROM read_json_auto('{meta_gz}', union_by_name=true)
            ) TO '{meta_parquet(category)}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """)

    # The merged file inherits every review column via SELECT r.*, so it must be
    # invalidated whenever REVIEW_COLUMNS grows, not only when its own columns do.
    merged_cols = (*REVIEW_COLUMNS, "source_category", "product_title", "price")
    if _needs_build(merged_parquet(category), merged_cols, {"price": "double"}, force):
        print("    merging reviews with metadata")
        con.execute(f"""
            COPY (
                SELECT r.*, '{category}' AS source_category,
                       m.title AS product_title,
                       -- TRY_CAST, not CAST: Video_Games carries 36 prices like
                       -- "from 26.97", which makes DuckDB type the whole column
                       -- as JSON. Left alone, unioning categories degrades price
                       -- to a string and numeric filtering stops working.
                       -- Unparseable values become NULL, so _field omits them.
                       TRY_CAST(m.price AS DOUBLE) AS price,
                       m.average_rating, m.main_category, m.store
                FROM read_parquet('{reviews_parquet(category)}') r
                LEFT JOIN read_parquet('{meta_parquet(category)}') m
                       USING (parent_asin)
            ) TO '{merged_parquet(category)}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """)

    return merged_parquet(category)


def build_corpus(con, categories, limit=None):
    """Aggregate merged categories into one product-grain corpus.

    Parameters
    ----------
    con : duckdb.DuckDBPyConnection
        Open DuckDB connection.
    categories : sequence of str
        Categories to combine.
    limit : int or None, optional
        Keep at most this many products per category, most-reviewed first. Used
        for fast smoke tests. Default is None, meaning no cap.

    Returns
    -------
    pandas.DataFrame
        One row per product, including ``source_category`` and ``doc_text``.

    Notes
    -----
    A ``parent_asin`` appearing in more than one category is kept once, assigned
    to whichever category holds more of its reviews. Duplicate ids would give
    the retrievers two entries under one key and double-count in hybrid fusion.
    """
    sources = ", ".join(f"'{merged_parquet(c)}'" for c in categories)
    per_category = f"QUALIFY row_number() OVER w <= {limit}" if limit else ""
    window = (
        "WINDOW w AS (PARTITION BY source_category ORDER BY count(*) DESC)"
        if limit
        else ""
    )

    products = con.execute(f"""
        WITH grouped AS (
            SELECT
                parent_asin,
                ANY_VALUE(source_category)  AS source_category,
                ANY_VALUE(product_title)    AS product_title,
                ANY_VALUE(main_category)    AS main_category,
                ANY_VALUE(store)            AS store,
                ANY_VALUE(price)            AS price,
                ANY_VALUE(average_rating)   AS avg_rating,
                LIST(text)                  AS reviews,
                LIST(title)                 AS review_titles,
                LIST(helpful_vote)          AS helpful_votes,
                count(*)                    AS n_reviews
            FROM read_parquet([{sources}], union_by_name=true)
            GROUP BY parent_asin, source_category
            {window}
            {per_category}
        ),
        deduped AS (
            SELECT *, row_number() OVER (
                PARTITION BY parent_asin ORDER BY n_reviews DESC
            ) AS rn
            FROM grouped
        )
        SELECT * EXCLUDE (rn) FROM deduped WHERE rn = 1
    """).df()

    print(f"  building documents for {len(products):,} products")
    products["doc_text"] = [build_document(p) for p in products.to_dict("records")]
    return products


def validate_corpus(products, categories):
    """Check corpus invariants before the expensive indexing stages run.

    Parameters
    ----------
    products : pandas.DataFrame
        The combined corpus, including ``doc_text``.
    categories : sequence of str
        Categories the corpus was built from.

    Returns
    -------
    pandas.DataFrame
        The unchanged `products`, so this can be used inline.

    Raises
    ------
    ValueError
        If any invariant fails. All failures are reported together rather than
        one at a time.

    Notes
    -----
    Embedding this corpus costs roughly 40 minutes, so it is worth two seconds
    to confirm it is sane first. Each check corresponds to a defect that has
    actually occurred in this project.
    """
    problems = []

    n_dupes = int(products["parent_asin"].duplicated().sum())
    if n_dupes:
        problems.append(
            f"{n_dupes:,} duplicate parent_asin values. Retrievers key on this, "
            f"so duplicates double-count during hybrid fusion."
        )

    empty = int((products["doc_text"].fillna("").str.len() < MIN_DOC_CHARS).sum())
    if empty:
        problems.append(
            f"{empty:,} documents shorter than {MIN_DOC_CHARS} characters. "
            f"These products are effectively unretrievable."
        )

    # `_field` renders a missing value as the literal string 'nan'. A standalone
    # 'nan' can legitimately appear in review prose, so match the field pattern.
    nan_fields = int(products["doc_text"].str.contains(": nan\n", regex=False).sum())
    if nan_fields:
        problems.append(
            f"{nan_fields:,} documents contain a field rendered as 'nan'. "
            f"BM25 would index it as an ordinary searchable word."
        )

    present = set(products["source_category"])
    missing = [c for c in categories if c not in present]
    if missing:
        problems.append(f"no products from requested categories: {missing}")

    if problems:
        raise ValueError(
            "Corpus validation failed:\n"
            + "\n".join(f"  - {p}" for p in problems)
            + "\nRefusing to write a corpus the indexes would be built from."
        )

    print(f"  validated: {len(products):,} products, no duplicate or empty documents")
    return products


def download_data(categories=None, limit=None, force=False):
    """Run the full ETL for the given categories.

    Parameters
    ----------
    categories : sequence of str or None, optional
        Categories to include. Defaults to ``utils.CATEGORIES``.
    limit : int or None, optional
        Keep at most this many products per category. Default is None.
    force : bool, optional
        Rebuild every stage, including cached per-category files.

    Returns
    -------
    dict
        The manifest describing the built corpus.
    """
    categories = validate_categories(categories or CATEGORIES)
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()

    # Timed per stage, because the two costs are very different and a reproducer
    # needs to know which one they are waiting on. Preparing categories is
    # dominated by a 1.2 GB download on a first run and is nearly free once the
    # gzipped files are cached; combining always runs.
    print(f"Categories: {', '.join(categories)}")
    started = time.perf_counter()
    for category in categories:
        prepare_category(con, category, force=force)
    prepare_s = time.perf_counter() - started

    print("\nCombining into one corpus")
    started = time.perf_counter()
    products = build_corpus(con, categories, limit=limit)
    validate_corpus(products, categories)
    products.to_parquet(PRODUCTS_FILE, compression="zstd", index=False)
    combine_s = time.perf_counter() - started

    manifest = write_manifest(
        categories=categories,
        n_products=len(products),
        n_reviews=int(products["n_reviews"].sum()),
        limit=limit,
    )

    print(f"\nWrote {PRODUCTS_FILE.name}")
    for category, n in products["source_category"].value_counts().items():
        print(f"  {category:<24}{n:>9,} products")
    print(
        f"  {'TOTAL':<24}{len(products):>9,} products, "
        f"{manifest['n_reviews']:,} reviews"
    )
    print(
        f"\nTook {format_duration(prepare_s + combine_s)}"
        f"  (prepare {format_duration(prepare_s)},"
        f" combine {format_duration(combine_s)})"
    )
    print("Next: python src/bm25.py && python src/semantic.py")
    return manifest


def main():
    """Parse arguments and run the ETL."""
    parser = argparse.ArgumentParser(
        description="Prepare a combined Amazon Reviews 2023 corpus."
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=None,
        help=f"categories to include (default: {' '.join(CATEGORIES)})",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="keep at most N products per category, for a fast smoke test",
    )
    parser.add_argument(
        "--force", action="store_true", help="rebuild stages even if outputs exist"
    )
    args = parser.parse_args()
    download_data(categories=args.categories, limit=args.limit, force=args.force)


if __name__ == "__main__":
    main()
