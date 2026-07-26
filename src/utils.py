"""Shared paths and text utilities for the retrieval pipeline.

The tokenizer defined here is used for BOTH corpus construction and query
processing. BM25 matches a tokenized query against a tokenized corpus, so the
two must be produced by the same function. Tokenizing them differently degrades
retrieval silently, with no error raised.
"""

import re
from pathlib import Path

# --- paths -----------------------------------------------------------------
# Anchored to the repo root so these resolve identically from src/, notebooks/,
# or the project root.
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

CATEGORY = "Appliances"

PRODUCTS_FILE = PROCESSED_DATA_DIR / f"{CATEGORY}_products.parquet"
MERGED_FILE = PROCESSED_DATA_DIR / f"{CATEGORY}_merged.parquet"
TOKENIZED_CORPUS_FILE = PROCESSED_DATA_DIR / f"{CATEGORY}_tokenized_corpus.parquet"
FAISS_INDEX_FILE = PROCESSED_DATA_DIR / f"{CATEGORY}_faiss.index"
FAISS_DOC_IDS_FILE = PROCESSED_DATA_DIR / f"{CATEGORY}_faiss_doc_ids.parquet"

# --- embeddings ------------------------------------------------------------
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# all-MiniLM-L6-v2 silently truncates input beyond this many word-piece tokens.
# About 40 percent of our documents exceed it, so only the leading portion of a
# long document influences its vector. BM25 has no such limit.
EMBEDDING_MAX_TOKENS = 256

# --- tokenization ----------------------------------------------------------
_HTML_TAG = re.compile(r"<[^>]+>")
_TOKEN = re.compile(r"[a-z0-9]+")

# Used only if the NLTK corpus is unavailable, so that a fresh clone still runs.
_FALLBACK_STOPWORDS = frozenset(
    """
a about above after again against all am an and any are aren as at be because
been before being below between both but by can cannot could couldn did didn do
does doesn doing don down during each few for from further had hadn has hasn
have haven having he her here hers herself him himself his how i if in into is
isn it its itself just me more most mustn my myself no nor not now of off on
once only or other ought our ours ourselves out over own same shan she should
shouldn so some such than that the their theirs them themselves then there
these they this those through to too under until up very was wasn we were weren
what when where which while who whom why with won would wouldn you your yours
yourself yourselves
""".split()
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
