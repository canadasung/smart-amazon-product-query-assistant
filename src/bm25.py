"""BM25 keyword retrieval over the combined product corpus.

One document is one product, identified by ``parent_asin``. Searches return
``(parent_asin, score)`` pairs rather than corpus positions, so callers never
depend on row ordering staying in sync across retrievers.

Persistence stores the tokenized corpus as Parquet and rebuilds the BM25 index
on load, which is cheap relative to reading the corpus back and avoids the
version fragility and arbitrary-code-execution risk of pickling the index.

Build the index from the command line:

    python src/bm25.py
"""

import argparse
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rank_bm25 import BM25Okapi

from utils import (
    PRODUCTS_FILE,
    TOKENIZED_CORPUS_FILE,
    check_fingerprint,
    corpus_fingerprint,
    format_duration,
    tokenize,
)

FINGERPRINT_KEY = b"corpus_fingerprint"


class BM25Search:
    """BM25 retriever over product documents.

    Parameters
    ----------
    doc_ids : sequence of str
        ``parent_asin`` for each document, aligned with `tokenized_corpus`.
    tokenized_corpus : sequence of list of str
        Token lists, one per document.
    k1 : float, optional
        BM25 term-frequency saturation. Higher values let repeated terms keep
        adding score. Default is 1.5.
    b : float, optional
        BM25 length normalization, from 0 (off) to 1 (full). Default is 0.75.

    Attributes
    ----------
    doc_ids : numpy.ndarray
        Document identifiers.
    bm25 : rank_bm25.BM25Okapi
        The underlying index.

    Raises
    ------
    ValueError
        If `doc_ids` and `tokenized_corpus` have different lengths.
    """

    def __init__(self, doc_ids, tokenized_corpus, k1=1.5, b=0.75):
        """Build the index. See the class docstring for parameters."""
        if len(doc_ids) != len(tokenized_corpus):
            raise ValueError(
                f"doc_ids ({len(doc_ids)}) and tokenized_corpus "
                f"({len(tokenized_corpus)}) must be the same length"
            )
        self.doc_ids = np.asarray(doc_ids, dtype=object)
        self.tokenized_corpus = tokenized_corpus
        self.k1 = k1
        self.b = b
        self.bm25 = BM25Okapi(tokenized_corpus, k1=k1, b=b)

    def __len__(self):
        """Return the number of indexed documents."""
        return len(self.doc_ids)

    @classmethod
    def build(cls, doc_ids, documents, **kwargs):
        """Tokenize raw document text and construct the index.

        Parameters
        ----------
        doc_ids : sequence of str
            ``parent_asin`` for each document.
        documents : sequence of str
            Raw document text, typically from ``build_document``.
        **kwargs
            Passed through to the constructor (``k1``, ``b``).

        Returns
        -------
        BM25Search
            A ready-to-search index.
        """
        return cls(doc_ids, [tokenize(d) for d in documents], **kwargs)

    @classmethod
    def from_products(cls, path=PRODUCTS_FILE, text_column="doc_text", **kwargs):
        """Build the index from the products Parquet file.

        Parameters
        ----------
        path : pathlib.Path or str, optional
            Products Parquet file. Defaults to ``utils.PRODUCTS_FILE``.
        text_column : str, optional
            Column holding the document text. Default is ``"doc_text"``.
        **kwargs
            Passed through to :meth:`build`.

        Returns
        -------
        BM25Search
            A ready-to-search index.

        Raises
        ------
        KeyError
            If `text_column` is absent, meaning ``download_data.py`` has not yet
            materialized the document text into the products file.
        """
        # Check the schema first so a missing column gives an actionable error
        # rather than pyarrow's generic one.
        available = pq.read_schema(path).names
        if text_column not in available:
            raise KeyError(
                f"{path} has no '{text_column}' column (found: {available}). "
                f"Add it in download_data.py by applying build_document to each "
                f"product and writing the result alongside parent_asin."
            )
        df = pd.read_parquet(path, columns=["parent_asin", text_column])
        return cls.build(df["parent_asin"].tolist(), df[text_column].tolist(), **kwargs)

    def save(self, path=TOKENIZED_CORPUS_FILE):
        """Persist the tokenized corpus as Parquet.

        Parameters
        ----------
        path : pathlib.Path or str, optional
            Destination file. Defaults to ``utils.TOKENIZED_CORPUS_FILE``.

        Notes
        -----
        The BM25 index itself is not stored. :meth:`load` rebuilds it, which
        avoids pickle entirely.

        The corpus fingerprint is embedded in the Parquet schema metadata so
        :meth:`load` can refuse an index built from a different category set.
        """
        table = pa.table(
            {
                "doc_id": pa.array(self.doc_ids.tolist(), type=pa.string()),
                "tokens": pa.array(self.tokenized_corpus, type=pa.list_(pa.string())),
            }
        )
        table = table.replace_schema_metadata(
            {FINGERPRINT_KEY: (corpus_fingerprint() or "").encode()}
        )
        pq.write_table(table, path, compression="zstd")

    @classmethod
    def load(cls, path=TOKENIZED_CORPUS_FILE, **kwargs):
        """Load a saved tokenized corpus and rebuild the index.

        Parameters
        ----------
        path : pathlib.Path or str, optional
            Parquet file written by :meth:`save`.
        **kwargs
            Passed through to the constructor (``k1``, ``b``).

        Returns
        -------
        BM25Search
            A ready-to-search index.

        Raises
        ------
        RuntimeError
            If the saved index was built from a different corpus than the one
            currently described by ``corpus_manifest.json``.
        """
        table = pq.read_table(path)
        stored = (table.schema.metadata or {}).get(FINGERPRINT_KEY, b"").decode()
        check_fingerprint(stored or None, f"BM25 index ({path})")
        return cls(
            table["doc_id"].to_pylist(),
            table["tokens"].to_pylist(),
            **kwargs,
        )

    def search(self, query, k=5):
        """Return the top-k documents for a query.

        Parameters
        ----------
        query : str
            Raw user query. Tokenized with the same function as the corpus.
        k : int, optional
            Number of results. Default is 5.

        Returns
        -------
        list of tuple of (str, float)
            ``(parent_asin, score)`` pairs, highest score first. Empty if the
            query has no tokens left after preprocessing.
        """
        tokens = tokenize(query)
        if not tokens:
            return []

        scores = self.bm25.get_scores(tokens)
        k = min(k, len(scores))

        # argpartition finds the top k without fully sorting all 231,568 scores
        top = np.argpartition(scores, -k)[-k:]
        top = top[np.argsort(scores[top])[::-1]]

        return [(str(self.doc_ids[i]), float(scores[i])) for i in top]

    def search_scores(self, query):
        """Return raw scores for every document, for hybrid fusion.

        Parameters
        ----------
        query : str
            Raw user query.

        Returns
        -------
        numpy.ndarray
            Scores aligned with ``self.doc_ids``. All zeros if the query has no
            tokens after preprocessing.
        """
        tokens = tokenize(query)
        if not tokens:
            return np.zeros(len(self.doc_ids))
        return self.bm25.get_scores(tokens)


def main():
    """Build the BM25 index from the products file and save the tokenized corpus."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--products", default=PRODUCTS_FILE, help="products Parquet")
    parser.add_argument("--out", default=TOKENIZED_CORPUS_FILE, help="output Parquet")
    parser.add_argument("--query", help="search the saved index instead of rebuilding")
    parser.add_argument(
        "--build",
        action="store_true",
        help="rebuild even when --query is given, then run the query as a smoke test",
    )
    args = parser.parse_args()

    # A bare --query searches the existing index. Rebuilding on every search
    # would overwrite the tokenized corpus and cost 35 seconds for a result the
    # saved index can produce immediately.
    if args.query and not args.build:
        index = BM25Search.load(args.out)
        print(f"Loaded {len(index):,} documents from {args.out}")
    else:
        print(f"Building BM25 index from {args.products}")
        started = time.perf_counter()
        index = BM25Search.from_products(args.products)
        print(f"  indexed {len(index):,} documents")
        index.save(args.out)
        print(f"  saved tokenized corpus to {args.out}")
        print(f"  done in {format_duration(time.perf_counter() - started)}")

    if args.query:
        print(f"\nTop 5 for {args.query!r}:")
        for asin, score in index.search(args.query):
            print(f"  {score:7.3f}  {asin}")


if __name__ == "__main__":
    main()
