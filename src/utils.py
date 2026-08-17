"""Shared paths and text utilities for the retrieval pipeline.

The tokenizer defined here is used for BOTH corpus construction and query
processing. BM25 matches a tokenized query against a tokenized corpus, so the
two must be produced by the same function. Tokenizing them differently degrades
retrieval silently, with no error raised.
"""

import hashlib
import json
import re
from pathlib import Path

# --- paths -----------------------------------------------------------------
# Anchored to the repo root so these resolve identically from src/, notebooks/,
# or the project root.
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# --- categories ------------------------------------------------------------
# The corpus is the union of these Amazon Reviews 2023 categories. Override per
# run with `--categories`, for example:
#     python src/download_data.py --categories Appliances
#     python src/download_data.py --categories Software Video_Games
# Names must match the dataset's file naming, using underscores. See
# https://amazon-reviews-2023.github.io/ for the full list (VALID_CATEGORIES below).
CATEGORIES = ["Appliances", "Video_Games"]

BASE_URL = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw"

# Every category the dataset publishes, each verified to resolve at BASE_URL.
# Used to reject typos up front, since an unknown name otherwise surfaces as an
# opaque urllib error only after other categories have already downloaded.
VALID_CATEGORIES = frozenset(
    [
        "All_Beauty",
        "Amazon_Fashion",
        "Appliances",
        "Arts_Crafts_and_Sewing",
        "Automotive",
        "Baby_Products",
        "Beauty_and_Personal_Care",
        "Books",
        "CDs_and_Vinyl",
        "Cell_Phones_and_Accessories",
        "Clothing_Shoes_and_Jewelry",
        "Digital_Music",
        "Electronics",
        "Gift_Cards",
        "Grocery_and_Gourmet_Food",
        "Handmade_Products",
        "Health_and_Household",
        "Health_and_Personal_Care",
        "Home_and_Kitchen",
        "Industrial_and_Scientific",
        "Kindle_Store",
        "Magazine_Subscriptions",
        "Movies_and_TV",
        "Musical_Instruments",
        "Office_Products",
        "Patio_Lawn_and_Garden",
        "Pet_Supplies",
        "Software",
        "Sports_and_Outdoors",
        "Subscription_Boxes",
        "Tools_and_Home_Improvement",
        "Toys_and_Games",
        "Unknown",
        "Video_Games",
    ]
)


def validate_categories(categories):
    """Reject unknown category names before any download starts.

    Parameters
    ----------
    categories : sequence of str
        Requested category names.

    Returns
    -------
    list of str
        The validated names, unchanged.

    Raises
    ------
    ValueError
        If any name is not a published dataset category. The message suggests
        close matches, since underscores instead of spaces is the usual mistake.
    """
    unknown = [c for c in categories if c not in VALID_CATEGORIES]
    if not unknown:
        return list(categories)

    import difflib

    lines = []
    for name in unknown:
        close = difflib.get_close_matches(
            name, sorted(VALID_CATEGORIES), n=3, cutoff=0.5
        )
        hint = f" Did you mean: {', '.join(close)}?" if close else ""
        lines.append(f"  {name!r}{hint}")
    raise ValueError(
        "Unknown category name(s). Names use underscores, not spaces.\n"
        + "\n".join(lines)
        + f"\nAll {len(VALID_CATEGORIES)} valid names: "
        + ", ".join(sorted(VALID_CATEGORIES))
    )


# --- per-category intermediates --------------------------------------------
# Cached independently per category, so adding a category re-downloads and
# re-merges only the new one.


def reviews_url(category):
    """Return the remote review file URL for a category.

    Parameters
    ----------
    category : str
        Dataset category name, for example ``"Video_Games"``.

    Returns
    -------
    str
        URL of the gzipped review JSONL.
    """
    return f"{BASE_URL}/review_categories/{category}.jsonl.gz"


def meta_url(category):
    """Return the remote metadata file URL for a category.

    Parameters
    ----------
    category : str
        Dataset category name.

    Returns
    -------
    str
        URL of the gzipped metadata JSONL.
    """
    return f"{BASE_URL}/meta_categories/meta_{category}.jsonl.gz"


def reviews_jsonl(category):
    """Return the local path for a category's downloaded review JSONL."""
    return RAW_DATA_DIR / f"{category}.jsonl.gz"


def meta_jsonl(category):
    """Return the local path for a category's downloaded metadata JSONL."""
    return RAW_DATA_DIR / f"meta_{category}.jsonl.gz"


def reviews_parquet(category):
    """Return the local path for a category's column-pruned review Parquet."""
    return RAW_DATA_DIR / f"{category}_reviews_raw.parquet"


def meta_parquet(category):
    """Return the local path for a category's column-pruned metadata Parquet."""
    return RAW_DATA_DIR / f"{category}_meta_raw.parquet"


def merged_parquet(category):
    """Return the local path for a category's review-grain merged Parquet."""
    return PROCESSED_DATA_DIR / f"{category}_merged.parquet"


# --- combined artifacts ----------------------------------------------------
# Built from all categories at once. No category prefix, because their contents
# depend on the whole CATEGORIES list rather than any single category.
PRODUCTS_FILE = PROCESSED_DATA_DIR / "products.parquet"
TOKENIZED_CORPUS_FILE = PROCESSED_DATA_DIR / "tokenized_corpus.parquet"
FAISS_INDEX_FILE = PROCESSED_DATA_DIR / "faiss.index"
FAISS_DOC_IDS_FILE = PROCESSED_DATA_DIR / "faiss_doc_ids.parquet"
MANIFEST_FILE = PROCESSED_DATA_DIR / "corpus_manifest.json"

# Everything above is production state that `src/` builds and both indexes read.
# Notebooks write here instead.
#
# `notebooks/exploration.ipynb` used to write PRODUCTS_FILE directly. Re-running
# it for a sample look overwrote the real corpus, using a copy of
# `build_document` that had drifted from `src/`, which put `Store: nan` back
# into three documents and invalidated both indexes. Exploration must not be
# able to destroy the corpus, so it writes scratch copies here.
#
# Covered by tests/test_notebooks.py.
SCRATCH_DIR = PROCESSED_DATA_DIR / "_scratch"


# --- build timing ----------------------------------------------------------
# The build scripts report how long each stage took. Embedding takes about 25
# minutes on this machine and roughly twice that on CPU, and sentence-transformers
# hides its progress bar when output is redirected, so a piped run shows nothing
# at all for 20+ minutes. Someone reproducing the project on unfamiliar hardware
# cannot otherwise tell a slow run from a hung one.


def format_duration(seconds):
    """Render an elapsed time in units a reader can scan.

    Parameters
    ----------
    seconds : float
        Elapsed seconds.

    Returns
    -------
    str
        ``"8.3s"``, ``"1m 14s"``, or ``"1h 03m"`` depending on magnitude.

    Examples
    --------
    >>> format_duration(8.25)
    '8.2s'
    >>> format_duration(74)
    '1m 14s'
    >>> format_duration(3780)
    '1h 03m'
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        return f"{int(seconds // 60)}m {int(seconds % 60):02d}s"
    return f"{int(seconds // 3600)}h {int(seconds % 3600 // 60):02d}m"


# --- corpus manifest -------------------------------------------------------
# Records which categories the built corpus actually contains. Indexes compare
# their stored fingerprint against it on load, so a corpus rebuilt with a
# different category list cannot be silently searched through a stale index.


def corpus_content_hash(path=None, batch_size=20_000):
    """Hash the document text of a corpus.

    Parameters
    ----------
    path : pathlib.Path or None, optional
        Products Parquet file. None resolves to ``PRODUCTS_FILE``.
    batch_size : int, optional
        Rows read per batch, to bound memory. Default is 20,000.

    Returns
    -------
    str or None
        A 12-character hex digest, or None if the file does not exist.

    Notes
    -----
    Order-independent: each document is hashed, the digests are sorted, and the
    sorted sequence is hashed. Parquet row order is not guaranteed stable across
    rebuilds, and both indexes store their ``doc_id`` mapping explicitly, so a
    reordered corpus is not stale and must not trigger a spurious rebuild.

    Costs about 1.5 seconds for 231,568 documents, against roughly 40 minutes to
    re-embed them, so it is cheap insurance.
    """
    import pyarrow.parquet as pq

    path = Path(PRODUCTS_FILE if path is None else path)
    if not path.exists():
        return None

    digests = []
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=batch_size, columns=["doc_text"]
    ):
        for text in batch.column(0).to_pylist():
            digests.append(hashlib.sha256((text or "").encode()).digest())
    digests.sort()
    return hashlib.sha256(b"".join(digests)).hexdigest()[:12]


def write_manifest(categories, n_products, n_reviews, limit=None, path=None):
    """Record what the built corpus contains.

    Parameters
    ----------
    categories : sequence of str
        Categories included in the corpus.
    n_products : int
        Number of product documents.
    n_reviews : int
        Number of review rows the products were aggregated from.
    limit : int or None, optional
        Per-category product cap used, if any. ``None`` means no cap.
    path : pathlib.Path or None, optional
        Destination JSON file. None resolves to ``MANIFEST_FILE`` at call time.

    Returns
    -------
    dict
        The manifest that was written.

    Notes
    -----
    `path` defaults to None rather than to ``MANIFEST_FILE`` directly, because a
    default argument binds once at import and could not then be redirected.
    """
    path = MANIFEST_FILE if path is None else path
    manifest = {
        "categories": sorted(categories),
        "n_products": int(n_products),
        "n_reviews": int(n_reviews),
        "limit": limit,
        "embedding_model": EMBEDDING_MODEL,
        # Catches a build_document or tokenizer change that leaves the category
        # list and product count untouched, which categories@count cannot see.
        "doc_text_sha": corpus_content_hash(),
    }
    Path(path).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def read_manifest(path=None):
    """Load the corpus manifest.

    Parameters
    ----------
    path : pathlib.Path or None, optional
        Manifest JSON file. None resolves to ``MANIFEST_FILE`` at call time, so
        the constant can be redirected (in tests, or for a second corpus).

    Returns
    -------
    dict or None
        The manifest, or None if it does not exist.
    """
    path = Path(MANIFEST_FILE if path is None else path)
    return json.loads(path.read_text()) if path.exists() else None


def corpus_fingerprint(manifest=None):
    """Summarize a corpus as a short string for staleness comparison.

    Parameters
    ----------
    manifest : dict or None, optional
        A manifest. When None, the on-disk manifest is read.

    Returns
    -------
    str or None
        ``"cat1+cat2@n_products#doc_text_sha"``, or None if no manifest exists.
        The ``#sha`` suffix is omitted for manifests written before content
        hashing existed.

    Notes
    -----
    The ``categories@count`` part catches a changed category list. The ``#sha``
    part catches a changed ``build_document`` or tokenizer, which leaves both
    the category list and the product count identical.
    """
    manifest = manifest if manifest is not None else read_manifest()
    if manifest is None:
        return None
    base = f"{'+'.join(manifest['categories'])}@{manifest['n_products']}"
    sha = manifest.get("doc_text_sha")
    return f"{base}#{sha}" if sha else base


def check_fingerprint(stored, what):
    """Raise if an index was built from a different corpus than the current one.

    Parameters
    ----------
    stored : str or None
        Fingerprint recorded when the index was saved.
    what : str
        Human-readable index name, used in the error message.

    Raises
    ------
    RuntimeError
        If the stored fingerprint does not match the current corpus manifest.

    Notes
    -----
    Missing fingerprints on either side are tolerated with no error, so indexes
    built before manifests existed still load.

    An index saved before content hashing existed carries no ``#sha`` suffix.
    Rather than forcing a needless rebuild, only the parts both sides carry are
    compared. Re-saving such an index upgrades it to the full fingerprint.
    """
    current = corpus_fingerprint()
    if stored is None or current is None or stored == current:
        return

    # Compare only what both fingerprints carry, so an older index without a
    # content hash is still checked on categories and product count.
    if "#" not in stored and stored == current.split("#", 1)[0]:
        return

    raise RuntimeError(
        f"{what} was built from corpus '{stored}' but the current corpus is "
        f"'{current}'. Rebuild the index, or restore the matching corpus."
    )


# --- embeddings ------------------------------------------------------------
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# all-MiniLM-L6-v2 silently truncates input beyond this many word-piece tokens.
# 47.8 percent of our documents exceed it (39.9% Appliances, 53.3% Video
# Games), so for nearly half the corpus only the leading portion influences
# the vector. BM25 has no such limit and reads every word.
EMBEDDING_MAX_TOKENS = 256

# Minimum top-1 cosine for a query to count as being about this corpus.
#
# Measured on the built corpus. Off-topic queries ("what's 1+1?", "who was the
# first president of France", "how do I treat a sprained ankle") peak at 0.376,
# while the weakest legitimate query in data/queries.csv, "gift for someone
# moving into their first apartment", scores 0.437. 0.40 sits between them.
#
# Erring low is deliberate: a weak answer is a better failure than a false
# refusal, and vague-but-legitimate queries look much like off-topic ones to an
# embedding model. The margin is only 0.061, so raise this with care.
#
# Corpus-specific. Adding a category shifts the score distribution and this
# should be re-measured.
SCOPE_MIN_SCORE = 0.40

# --- language models -------------------------------------------------------
# Both hosted models are served by Groq and share one GROQ_API_KEY. The
# "openai/" prefix names the model's origin, not the endpoint: GPT-OSS is
# OpenAI's open-weights model, so no OpenAI account is involved.
#
# Was `llama-3.3-70b-versatile` until Groq announced its decommission on
# 2026-08-16. Groq suggested GPT-OSS 120B or Qwen3.6 27B. GPT-OSS 120B was
# chosen because Qwen3.6 is a reasoning model whose reply content begins with a
# <think> block, which would render raw chain-of-thought into the app and into
# every evaluation report. Adopting it would mean stripping that first.
#
# The comparison model stays GPT-OSS 20B, so the pair is now one family at two
# sizes. That is a cleaner controlled comparison than the previous cross-vendor
# pairing, and it tests the question this project already cares about: whether
# scale buys grounding. Everything in results/ was generated by the 70B model
# and is kept as the record of that run.
LLM_MODEL = "openai/gpt-oss-120b"
LLM_COMPARISON_MODEL = "openai/gpt-oss-20b"

# Local fallback. The "ollama:" prefix selects the provider; no key is needed.
# Groq's free tier allows roughly 22 full RAG calls per day at our context
# sizes, so iterate locally and spend hosted quota on final runs.
LLM_LOCAL_MODEL = "ollama:llama3.1:8b"

# Deterministic by default. Milestone 2 Step 4 compares prompt variants, and
# sampling noise would make it impossible to tell whether an output changed
# because the prompt improved or because the dice rolled differently. This is
# not a hard guarantee with hosted models, but it removes the dominant source.
LLM_TEMPERATURE = 0.0

# Ollama defaults to a 2048-token context REGARDLESS of what the model supports,
# and silently truncates anything longer. Measured: a 7,673-token prompt had
# 5,623 tokens discarded with no warning, and the model answered from the
# remaining fragment. Our top-5 RAG contexts average about 4,000 tokens and peak
# above 6,000, so this must be set explicitly. Ignored by hosted providers.
LLM_NUM_CTX = 8192

# --- tokenization ----------------------------------------------------------
_HTML_TAG = re.compile(r"<[^>]+>")
_TOKEN = re.compile(r"[a-z0-9]+")

# Used only if the NLTK corpus is unavailable, so that a fresh clone still runs.
_FALLBACK_STOPWORDS = frozenset(
    [
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "aren",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "cannot",
        "could",
        "couldn",
        "did",
        "didn",
        "do",
        "does",
        "doesn",
        "doing",
        "don",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "hadn",
        "has",
        "hasn",
        "have",
        "haven",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "isn",
        "it",
        "its",
        "itself",
        "just",
        "me",
        "more",
        "most",
        "mustn",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "ought",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "same",
        "shan",
        "she",
        "should",
        "shouldn",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "wasn",
        "we",
        "were",
        "weren",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "with",
        "won",
        "would",
        "wouldn",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    ]
)


def _load_stopwords():
    """Return the English stopword set, preferring NLTK with a bundled fallback.

    Returns
    -------
    frozenset of str
        Stopwords to exclude during tokenization.

    Notes
    -----
    Falls back to a bundled list when NLTK or its ``stopwords`` corpus is not
    installed, so the pipeline runs on a fresh clone without a download step.
    """
    try:
        from nltk.corpus import stopwords

        return frozenset(stopwords.words("english"))
    except Exception:
        return _FALLBACK_STOPWORDS


STOPWORDS = _load_stopwords()


def tokenize(text, min_token_len=2, remove_stopwords=True):
    """Tokenize text for BM25 indexing and querying.

    Applies, in order: HTML tag removal, lowercasing, alphanumeric token
    extraction, short-token filtering, and stopword removal.

    Parameters
    ----------
    text : str or None
        Raw document or query text. ``None`` and non-strings yield an empty list.
    min_token_len : int, optional
        Discard tokens shorter than this. Default is 2, which removes stray
        punctuation fragments. Note this also drops single digits, so a query
        like "1 liter" contributes only "liter".
    remove_stopwords : bool, optional
        Drop common English stopwords. Default is True.

    Returns
    -------
    list of str
        Tokens, in document order.

    Examples
    --------
    >>> tokenize("Stainless Steel <br />Water Bottle, 1 Liter!")
    ['stainless', 'steel', 'water', 'bottle', 'liter']
    """
    if not isinstance(text, str):
        return []

    text = _HTML_TAG.sub(" ", text)
    tokens = _TOKEN.findall(text.lower())

    if min_token_len > 1:
        tokens = [t for t in tokens if len(t) >= min_token_len]
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]

    return tokens
