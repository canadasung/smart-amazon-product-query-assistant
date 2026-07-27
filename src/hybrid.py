"""Hybrid retrieval: fuse BM25 and semantic results into one ranking.

The two retrievers disagree heavily. On the Milestone 1 query set their top-3
lists overlap 0 of 3 for most queries, and both are often right, just about
different products. Fusing them covers more ground than either alone.

The central difficulty is that their scores are not comparable. BM25 is
unbounded and corpus-relative (roughly 13 to 37 on this corpus); cosine
similarity is bounded to [-1, 1] (roughly 0.4 to 0.85 here). Averaging 23.9 and
0.704 is meaningless. Two standard answers are implemented:

``rrf``
    Reciprocal Rank Fusion. Discards scores and uses only ranks, so there is
    nothing to reconcile. Robust, and the usual default.

``weighted``
    Min-max normalize each retriever's scores into [0, 1], then take a weighted
    sum. Keeps magnitude information, but one outlying score compresses the rest.

The interface mirrors :class:`bm25.BM25Search` and
:class:`semantic.SemanticSearch`, returning ``(parent_asin, score)``.

Try it from the command line:

    python src/hybrid.py --query "quiet dishwasher for a small apartment"
"""

import argparse

# faiss must initialize before torch, or the process aborts with "OMP: Error
# #15". See docs/design-decisions.md section 9. Position within this sorted
# block is irrelevant; the import itself must stay.
import faiss  # noqa: F401
import numpy as np

from bm25 import BM25Search
from semantic import SemanticSearch

# Fetch this many candidates from each retriever before fusing. A document must
# appear in at least one candidate list to be reachable at all, so this bounds
# what hybrid can find. Larger costs little: BM25 already scored every document,
# and FAISS search is milliseconds.
DEFAULT_CANDIDATES = 200

# Dampens the advantage of top ranks in RRF. With k=60, rank 1 contributes
# 1/61 = 0.0164 and rank 2 contributes 1/62 = 0.0161, nearly equal. Without it
# (k=0) rank 1 would score 1.0 against rank 2's 0.5, so a single retriever's top
# hit would dominate. A large k makes fusion reward agreement between the two
# retrievers over confidence from one. 60 is the value from Cormack et al. 2009.
DEFAULT_RRF_K = 60


def reciprocal_rank_fusion(rankings, rrf_k=DEFAULT_RRF_K):
    """Fuse ranked lists by reciprocal rank, ignoring scores.

    Parameters
    ----------
    rankings : sequence of sequence of str
        One ranked list of document ids per retriever, best first.
    rrf_k : int, optional
        Rank damping constant. Default is 60.

    Returns
    -------
    dict of str to float
        Document id mapped to its fused score, higher being better.

    Notes
    -----
    Each retriever contributes ``1 / (rrf_k + rank)`` for every document it
    ranks, with `rank` 1-based. A document found by both retrievers accumulates
    two contributions, so consensus outranks a single retriever's confidence.

    Examples
    --------
    >>> fused = reciprocal_rank_fusion([["a", "b"], ["b", "a"]], rrf_k=0)
    >>> round(fused["a"], 3) == round(fused["b"], 3)
    True
    """
    scores = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
    return scores


def _min_max(values):
    """Scale an array into [0, 1], mapping a constant array to all ones.

    Parameters
    ----------
    values : numpy.ndarray
        Scores to normalize.

    Returns
    -------
    numpy.ndarray
        Normalized scores.

    Notes
    -----
    A constant array has no spread to normalize against. Returning ones rather
    than dividing by zero keeps a retriever that scored every candidate equally
    from silently contributing nothing.
    """
    values = np.asarray(values, dtype="float64")
    if values.size == 0:
        return values
    low, high = values.min(), values.max()
    if high - low < 1e-12:
        return np.ones_like(values)
    return (values - low) / (high - low)


def normalized_score_fusion(scored, alpha=0.5):
    """Fuse scored lists by min-max normalizing each, then weighting.

    Parameters
    ----------
    scored : tuple of (sequence of (str, float), sequence of (str, float))
        BM25 results and semantic results, each as ``(doc_id, score)`` pairs.
    alpha : float, optional
        Weight on BM25, from 0 to 1. Semantic receives ``1 - alpha``. Default
        is 0.5, an even split.

    Returns
    -------
    dict of str to float
        Document id mapped to its fused score in [0, 1].

    Notes
    -----
    Normalization is computed over the candidate pool, not the whole corpus, so
    fused scores shift if the pool size changes. They rank correctly but are not
    comparable across queries.

    A document missing from one retriever's candidates contributes 0 from that
    retriever rather than being dropped, so a strong single-retriever hit can
    still surface.
    """
    bm25_hits, semantic_hits = scored

    fused = {}
    for hits, weight in ((bm25_hits, alpha), (semantic_hits, 1.0 - alpha)):
        if not hits:
            continue
        ids = [doc_id for doc_id, _ in hits]
        normalized = _min_max([score for _, score in hits])
        for doc_id, value in zip(ids, normalized, strict=True):
            fused[doc_id] = fused.get(doc_id, 0.0) + weight * float(value)
    return fused


class HybridSearch:
    """Combine BM25 and semantic retrieval into a single ranking.

    Parameters
    ----------
    bm25 : bm25.BM25Search
        A loaded BM25 retriever.
    semantic : semantic.SemanticSearch
        A loaded semantic retriever.
    method : {"rrf", "weighted"}, optional
        Fusion strategy. Default is ``"rrf"``.
    alpha : float, optional
        BM25 weight when `method` is ``"weighted"``. Default is 0.5.
    rrf_k : int, optional
        Rank damping when `method` is ``"rrf"``. Default is 60.
    candidates : int, optional
        Candidates drawn from each retriever before fusing. Default is 200.

    Attributes
    ----------
    bm25, semantic
        The underlying retrievers.

    Raises
    ------
    ValueError
        If `method` is unknown, or `alpha` is outside [0, 1].
    """

    def __init__(
        self,
        bm25,
        semantic,
        method="rrf",
        alpha=0.5,
        rrf_k=DEFAULT_RRF_K,
        candidates=DEFAULT_CANDIDATES,
    ):
        """Wrap two retrievers. See the class docstring for parameters."""
        if method not in {"rrf", "weighted"}:
            raise ValueError(f"method must be 'rrf' or 'weighted', got {method!r}")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self.bm25 = bm25
        self.semantic = semantic
        self.method = method
        self.alpha = alpha
        self.rrf_k = rrf_k
        self.candidates = candidates

    def __len__(self):
        """Return the number of indexed documents."""
        return len(self.bm25)

    @classmethod
    def load(cls, **kwargs):
        """Load both retrievers from disk and wrap them.

        Parameters
        ----------
        **kwargs
            Passed to the constructor (``method``, ``alpha``, ``rrf_k``,
            ``candidates``).

        Returns
        -------
        HybridSearch
            A ready-to-search retriever.

        Notes
        -----
        Each underlying retriever validates the corpus fingerprint on load, so a
        stale index still raises here.
        """
        return cls(BM25Search.load(), SemanticSearch.load(), **kwargs)

    def _candidate_lists(self, query):
        """Retrieve candidates from both retrievers.

        Parameters
        ----------
        query : str
            Raw user query.

        Returns
        -------
        tuple of list
            BM25 hits and semantic hits, each ``(doc_id, score)`` pairs.
        """
        return (
            self.bm25.search(query, k=self.candidates),
            self.semantic.search(query, k=self.candidates),
        )

    def search(self, query, k=5):
        """Return the top-k documents after fusing both retrievers.

        Parameters
        ----------
        query : str
            Raw user query.
        k : int, optional
            Number of results. Default is 5.

        Returns
        -------
        list of tuple of (str, float)
            ``(parent_asin, fused_score)`` pairs, highest first. Scores are on
            the fusion method's own scale and are not comparable to raw BM25 or
            cosine values.
        """
        bm25_hits, semantic_hits = self._candidate_lists(query)
        if not bm25_hits and not semantic_hits:
            return []

        if self.method == "rrf":
            fused = reciprocal_rank_fusion(
                [[i for i, _ in bm25_hits], [i for i, _ in semantic_hits]],
                rrf_k=self.rrf_k,
            )
        else:
            fused = normalized_score_fusion(
                (bm25_hits, semantic_hits), alpha=self.alpha
            )

        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
        return ranked[:k]

    def explain(self, query, k=5):
        """Return fused results annotated with each retriever's contribution.

        Parameters
        ----------
        query : str
            Raw user query.
        k : int, optional
            Number of results. Default is 5.

        Returns
        -------
        list of dict
            One record per result with keys ``parent_asin``, ``score``,
            ``bm25_rank``, ``semantic_rank``, and ``found_by``. Ranks are 1-based
            or None when that retriever did not return the document.

        Notes
        -----
        Useful for understanding why fusion promoted a document, and for showing
        provenance in the app.
        """
        bm25_hits, semantic_hits = self._candidate_lists(query)
        bm25_rank = {i: r for r, (i, _) in enumerate(bm25_hits, start=1)}
        semantic_rank = {i: r for r, (i, _) in enumerate(semantic_hits, start=1)}

        records = []
        for doc_id, score in self.search(query, k=k):
            in_bm25, in_semantic = doc_id in bm25_rank, doc_id in semantic_rank
            records.append(
                {
                    "parent_asin": doc_id,
                    "score": score,
                    "bm25_rank": bm25_rank.get(doc_id),
                    "semantic_rank": semantic_rank.get(doc_id),
                    "found_by": (
                        "both"
                        if in_bm25 and in_semantic
                        else "bm25"
                        if in_bm25
                        else "semantic"
                    ),
                }
            )
        return records


def main():
    """Run a query through the hybrid retriever and print an explanation."""
    parser = argparse.ArgumentParser(description="Hybrid BM25 plus semantic search.")
    parser.add_argument("--query", required=True)
    parser.add_argument("--method", default="rrf", choices=["rrf", "weighted"])
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    hybrid = HybridSearch.load(method=args.method, alpha=args.alpha)
    print(f"{len(hybrid):,} documents, method={args.method}\n")
    print(f"{'rank':<5}{'score':>9}  {'found by':<9}{'bm25':>6}{'semantic':>10}  asin")
    for rank, row in enumerate(hybrid.explain(args.query, k=args.k), start=1):
        b = row["bm25_rank"] or "-"
        s = row["semantic_rank"] or "-"
        print(
            f"{rank:<5}{row['score']:>9.5f}  {row['found_by']:<9}{b:>6}{s:>10}  "
            f"{row['parent_asin']}"
        )


if __name__ == "__main__":
    main()
