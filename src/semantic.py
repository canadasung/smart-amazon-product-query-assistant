"""Semantic retrieval over the combined product corpus.

Embeds each product document with ``all-MiniLM-L6-v2`` and indexes the vectors
in FAISS. Vectors are L2-normalized and stored in an ``IndexFlatIP``, so inner
product equals cosine similarity and scores fall in [-1, 1].

The interface mirrors :class:`bm25.BM25Search`, including returning
``(parent_asin, score)`` pairs, so the Milestone 2 hybrid retriever can treat
the two interchangeably.

Persistence uses ``faiss.write_index`` plus a Parquet file of document ids.
Neither is pickle. LangChain's ``FAISS.save_local`` would write an ``index.pkl``
docstore and require ``allow_dangerous_deserialization=True`` to read it back.

Build the index from the command line:

    python src/semantic.py
"""

import argparse
import time

# faiss must load before torch. Both ship their own libomp.dylib, and whichever
# initializes second aborts the process with "OMP: Error #15". Importing faiss
# at module level loads conda's copy first; torch is then imported lazily inside
# resolve_device and build, by which point it reuses the already-loaded runtime.
# Do not move torch to a module-level import here.
import faiss
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from utils import (
    EMBEDDING_MODEL,
    FAISS_DOC_IDS_FILE,
    FAISS_INDEX_FILE,
    PRODUCTS_FILE,
    check_fingerprint,
    corpus_fingerprint,
    format_duration,
)

FINGERPRINT_KEY = b"corpus_fingerprint"


def resolve_device(device=None):
    """Pick the fastest available torch device.

    Parameters
    ----------
    device : str or None, optional
        Explicit device such as ``"cpu"`` or ``"mps"``. When None, Apple Metal
        is used if available, then CUDA, then CPU.

    Returns
    -------
    str
        A device string accepted by ``SentenceTransformer``.
    """
    if device is not None:
        return device

    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class SemanticSearch:
    """Dense-vector retriever over product documents.

    Parameters
    ----------
    doc_ids : sequence of str
        ``parent_asin`` for each vector, positionally aligned with `index`.
    index : faiss.Index
        A FAISS index holding L2-normalized vectors.
    model_name : str, optional
        SentenceTransformer model id. Defaults to ``utils.EMBEDDING_MODEL``.
    device : str or None, optional
        Torch device for query encoding. None auto-selects.

    Attributes
    ----------
    doc_ids : numpy.ndarray
        Document identifiers, indexed by FAISS position.
    index : faiss.Index
        The underlying vector index.

    Raises
    ------
    ValueError
        If `doc_ids` length does not match the number of vectors in `index`.
    """

    def __init__(self, doc_ids, index, model_name=EMBEDDING_MODEL, device=None):
        """Wrap a FAISS index. See the class docstring for parameters."""
        if len(doc_ids) != index.ntotal:
            raise ValueError(
                f"doc_ids ({len(doc_ids)}) and index ({index.ntotal}) "
                f"must describe the same number of documents"
            )
        self.doc_ids = np.asarray(doc_ids, dtype=object)
        self.index = index
        self.model_name = model_name
        self.device = resolve_device(device)
        self._model = None

    def __len__(self):
        """Return the number of indexed documents."""
        return len(self.doc_ids)

    @property
    def model(self):
        """Lazily load the SentenceTransformer used for query encoding.

        Returns
        -------
        sentence_transformers.SentenceTransformer
            The embedding model, loaded on first access.
        """
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    @classmethod
    def build(
        cls,
        doc_ids,
        documents,
        model_name=EMBEDDING_MODEL,
        device=None,
        batch_size=256,
        show_progress=True,
    ):
        """Embed documents and build a FAISS inner-product index.

        Parameters
        ----------
        doc_ids : sequence of str
            ``parent_asin`` for each document.
        documents : sequence of str
            Document text, typically the ``doc_text`` column.
        model_name : str, optional
            SentenceTransformer model id.
        device : str or None, optional
            Torch device. None auto-selects.
        batch_size : int, optional
            Encoding batch size. Default is 256.
        show_progress : bool, optional
            Display the encoding progress bar. Default is True.

        Returns
        -------
        SemanticSearch
            A ready-to-search index.

        Notes
        -----
        Embeddings are L2-normalized at encode time, which makes the inner
        product returned by ``IndexFlatIP`` equal to cosine similarity.
        """
        from sentence_transformers import SentenceTransformer

        device = resolve_device(device)
        model = SentenceTransformer(model_name, device=device)

        embeddings = model.encode(
            list(documents),
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        ).astype("float32")

        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)

        obj = cls(doc_ids, index, model_name=model_name, device=device)
        obj._model = model
        return obj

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
        SemanticSearch
            A ready-to-search index.

        Raises
        ------
        KeyError
            If `text_column` is absent, meaning ``download_data.py`` has not yet
            materialized the document text into the products file.
        """
        available = pq.read_schema(path).names
        if text_column not in available:
            raise KeyError(
                f"{path} has no '{text_column}' column (found: {available}). "
                f"Run download_data.py first."
            )
        df = pd.read_parquet(path, columns=["parent_asin", text_column])
        return cls.build(df["parent_asin"].tolist(), df[text_column].tolist(), **kwargs)

    def save(self, index_path=FAISS_INDEX_FILE, ids_path=FAISS_DOC_IDS_FILE):
        """Write the FAISS index and its document ids to disk.

        Parameters
        ----------
        index_path : pathlib.Path or str, optional
            Destination for the FAISS index.
        ids_path : pathlib.Path or str, optional
            Destination Parquet file for the id mapping.

        Notes
        -----
        ``faiss_pos`` is stored explicitly rather than relying on Parquet row
        order, so a reordered file cannot silently map vectors to the wrong
        products.

        The corpus fingerprint rides along in the Parquet schema metadata so
        :meth:`load` can refuse an index built from a different category set.
        """
        faiss.write_index(self.index, str(index_path))
        table = pa.table(
            {
                "faiss_pos": pa.array(range(len(self.doc_ids)), type=pa.int64()),
                "doc_id": pa.array(self.doc_ids.tolist(), type=pa.string()),
            }
        )
        table = table.replace_schema_metadata(
            {FINGERPRINT_KEY: (corpus_fingerprint() or "").encode()}
        )
        pq.write_table(table, ids_path, compression="zstd")

    @classmethod
    def load(cls, index_path=FAISS_INDEX_FILE, ids_path=FAISS_DOC_IDS_FILE, **kwargs):
        """Load a saved FAISS index and its document ids.

        Parameters
        ----------
        index_path : pathlib.Path or str, optional
            FAISS index written by :meth:`save`.
        ids_path : pathlib.Path or str, optional
            Parquet id mapping written by :meth:`save`.
        **kwargs
            Passed through to the constructor (``model_name``, ``device``).

        Returns
        -------
        SemanticSearch
            A ready-to-search index.

        Raises
        ------
        RuntimeError
            If the saved index was built from a different corpus than the one
            currently described by ``corpus_manifest.json``.
        """
        stored = (
            (pq.read_schema(ids_path).metadata or {}).get(FINGERPRINT_KEY, b"").decode()
        )
        check_fingerprint(stored or None, f"FAISS index ({index_path})")

        index = faiss.read_index(str(index_path))
        df = pd.read_parquet(ids_path).sort_values("faiss_pos")
        return cls(df["doc_id"].tolist(), index, **kwargs)

    def encode_query(self, query):
        """Embed a query into a normalized row vector.

        Parameters
        ----------
        query : str
            Raw user query.

        Returns
        -------
        numpy.ndarray
            Shape ``(1, EMBEDDING_DIM)``, float32, L2-normalized.
        """
        return self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")

    def search(self, query, k=5):
        """Return the top-k documents for a query.

        Parameters
        ----------
        query : str
            Raw user query.
        k : int, optional
            Number of results. Default is 5.

        Returns
        -------
        list of tuple of (str, float)
            ``(parent_asin, cosine_similarity)`` pairs, highest first.
        """
        k = min(k, self.index.ntotal)
        scores, positions = self.index.search(self.encode_query(query), k)
        return [
            (str(self.doc_ids[p]), float(s))
            for p, s in zip(positions[0], scores[0], strict=True)
            if p != -1
        ]

    def search_scores(self, query):
        """Return cosine similarity against every document, for hybrid fusion.

        Parameters
        ----------
        query : str
            Raw user query.

        Returns
        -------
        numpy.ndarray
            Scores aligned with ``self.doc_ids``.

        Notes
        -----
        This scores the entire corpus. Prefer :meth:`search` with an enlarged
        `k` when only a candidate pool is needed.
        """
        scores, positions = self.index.search(
            self.encode_query(query), self.index.ntotal
        )
        out = np.zeros(len(self.doc_ids), dtype="float32")
        out[positions[0]] = scores[0]
        return out


def main():
    """Build the semantic index from the products file and save it."""
    parser = argparse.ArgumentParser(description="Build the FAISS semantic index.")
    parser.add_argument("--products", default=PRODUCTS_FILE, help="products Parquet")
    parser.add_argument(
        "--index-out", default=FAISS_INDEX_FILE, help="FAISS index path"
    )
    parser.add_argument("--ids-out", default=FAISS_DOC_IDS_FILE, help="doc id Parquet")
    parser.add_argument("--device", default=None, help="cpu, mps, or cuda")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--query", help="search the saved index instead of rebuilding")
    parser.add_argument(
        "--build",
        action="store_true",
        help="re-embed even when --query is given (about 40 minutes)",
    )
    args = parser.parse_args()

    # A bare --query searches the existing index. Re-embedding on every search
    # would cost about 40 minutes for a result the saved index returns in
    # milliseconds, and would overwrite faiss.index in the process.
    if args.query and not args.build:
        index = SemanticSearch.load(args.index_out, args.ids_out)
        print(f"Loaded {len(index):,} documents from {args.index_out}")
    else:
        print(
            f"Embedding documents from {args.products} on {resolve_device(args.device)}"
        )
        # This stage dominates a rebuild and the progress bar disappears when
        # output is redirected, so report the rate as well as the total. Someone
        # on unfamiliar hardware can then extrapolate instead of waiting.
        started = time.perf_counter()
        index = SemanticSearch.from_products(
            args.products, device=args.device, batch_size=args.batch_size
        )
        elapsed = time.perf_counter() - started
        print(f"  indexed {len(index):,} documents, dim {index.index.d}")
        index.save(args.index_out, args.ids_out)
        print(f"  saved index to {args.index_out}")
        print(f"  saved doc ids to {args.ids_out}")
        print(
            f"  done in {format_duration(elapsed)} "
            f"({len(index) / elapsed:,.0f} documents/second)"
        )

    if args.query:
        print(f"\nTop 5 for {args.query!r}:")
        for asin, score in index.search(args.query):
            print(f"  {score:6.3f}  {asin}")


if __name__ == "__main__":
    main()
