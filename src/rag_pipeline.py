"""Retrieval-augmented generation over the Amazon product corpus.

Four stages, kept separate so each can be swapped or measured on its own, behind
a gate that decides whether they run at all:

    (scope gate)  ->  retrieve  ->  build context  ->  fill prompt  ->  generate

Because ``BM25Search``, ``SemanticSearch``, and ``HybridSearch`` all expose the
same ``search(query, k) -> [(parent_asin, score)]`` interface, the pipeline is
retriever-agnostic. Milestone 2 Step 2 (semantic RAG) and Step 3 (hybrid RAG)
are therefore the same class with a different retriever, not two pipelines.

Context is trimmed rather than dumped. Passing whole documents produces 4,000
to 6,000 token contexts; title, metadata, and two truncated reviews produce
roughly 600. That is an 85 percent reduction, which raises Groq's free-tier
budget from about 22 RAG calls per day to over 80, and both models answered
correctly from the trimmed form.

Run one query from the command line:

    python src/rag_pipeline.py --query "quiet dishwasher under 400 dollars"
    python src/rag_pipeline.py --query "..." --retriever semantic --prompt concise
    python src/rag_pipeline.py --query "..." --model ollama:llama3.1:8b
"""

import argparse
import re
import time
from dataclasses import dataclass, field

# faiss must initialize before torch, or the process aborts with "OMP: Error
# #15". See docs/design-decisions.md section 9.
import duckdb
import faiss  # noqa: F401
import pandas as pd

from bm25 import BM25Search
from hybrid import HybridSearch
from llm import get_llm
from prompts import DEFAULT_PROMPT, get_prompt
from semantic import SemanticSearch
from tools import search_block
from utils import LLM_MODEL, PRODUCTS_FILE, SCOPE_MIN_SCORE

# Reviews per product in the context. Documents hold up to 20, but generation
# quality did not need them and every extra review costs prompt tokens.
CONTEXT_REVIEWS = 2

# Characters per review in the context. Long enough to carry an opinion, short
# enough that five products stay near 600 tokens.
CONTEXT_REVIEW_CHARS = 180

# Contact details reviewers volunteered in their own review text. Measured on
# this corpus: 282 documents carry an email address and 112 a phone number, out
# of 231,568. Some are business support lines, but many are personal accounts
# posted while complaining about a return.
#
# These are stripped before the text enters the prompt rather than being handled
# by a prompt rule, because a rule asks the model to hold the address and
# decline to repeat it, which is strictly weaker than never sending it.
#
# The phone pattern requires an explicit separator. Without one it matches bare
# 10-digit runs, and this corpus is full of model and part numbers.
REDACTION_PATTERNS = (
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    re.compile(r"\(?\b\d{3}\)?[ .-]\d{3}[ .-]\d{4}\b"),
)

REDACTION_MARKER = "[contact detail removed]"

# Returned instead of calling the model when a query is out of scope.
OUT_OF_SCOPE_ANSWER = (
    "I can only help with product search over this Amazon catalogue "
    "(Appliances and Video Games). Try asking about a product, a problem with "
    "one, or what to buy for a particular need."
)

RETRIEVERS = {
    "bm25": BM25Search,
    "semantic": SemanticSearch,
    "hybrid": HybridSearch,
}

# Metadata is read-only and identical for every pipeline, so it is cached at
# module level rather than per instance. The app caches a pipeline per
# (retriever, model, prompt) combination, 27 in total; a per-instance copy would
# duplicate 35 MB each time, up to 1.0 GB of identical DataFrames.
_METADATA = None


def load_product_metadata():
    """Return the shared product metadata table, loading it once per process.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``parent_asin``, with the columns the context builder needs.
    """
    global _METADATA
    if _METADATA is None:
        _METADATA = pd.read_parquet(
            PRODUCTS_FILE,
            columns=[
                "parent_asin",
                "product_title",
                "source_category",
                "price",
                "avg_rating",
            ],
        ).set_index("parent_asin")
    return _METADATA


@dataclass
class RAGAnswer:
    """One generated answer with everything needed to audit it.

    Attributes
    ----------
    query : str
        The question asked.
    answer : str
        The generated text.
    sources : list of dict
        Products placed in the context, in rank order, each with
        ``parent_asin``, ``product_title``, ``source_category``, ``price``,
        ``avg_rating``, and ``score``.
    model : str
        Model identifier used.
    prompt : str
        Prompt variant name.
    retriever : str
        Retriever name.
    context_chars : int
        Size of the context block, for token budgeting.
    used_web_search : bool
        Whether live web results were appended to the context.
    scope_reason : str
        Why the scope gate refused, empty when the query was answered. Kept
        separate from `answer` so the refusal text stays user-facing and the
        threshold detail stays diagnostic.
    retrieval_s, generation_s : float
        Stage timings, kept separate so a slow answer can be attributed.
    """

    query: str
    answer: str
    sources: list = field(default_factory=list)
    model: str = ""
    prompt: str = ""
    retriever: str = ""
    context_chars: int = 0
    used_web_search: bool = False
    scope_reason: str = ""
    retrieval_s: float = 0.0
    generation_s: float = 0.0

    @property
    def elapsed_s(self):
        """Total time across retrieval and generation."""
        return round(self.retrieval_s + self.generation_s, 2)


def redact(text):
    """Strip volunteered contact details out of review text.

    Parameters
    ----------
    text : str
        Review text, before it is placed in the prompt context.

    Returns
    -------
    str
        The text with email addresses and phone numbers replaced by
        :data:`REDACTION_MARKER`.

    Notes
    -----
    Applied to review text only, never to titles or metadata, so a product
    legitimately named after a domain is untouched.

    Examples
    --------
    >>> redact("email me at a@b.com or call 555-123-4567")
    'email me at [contact detail removed] or call [contact detail removed]'
    >>> redact("part W10195416 fits model 1234567890")
    'part W10195416 fits model 1234567890'
    """
    for pattern in REDACTION_PATTERNS:
        text = pattern.sub(REDACTION_MARKER, text)
    return text


def _semantic_retriever(retriever):
    """Find the semantic retriever inside whatever retriever was configured.

    Parameters
    ----------
    retriever : object
        A ``BM25Search``, ``SemanticSearch``, or ``HybridSearch``.

    Returns
    -------
    SemanticSearch or None
        The semantic component, or ``None`` if there is not one.
    """
    if isinstance(retriever, SemanticSearch):
        return retriever
    return getattr(retriever, "semantic", None)


def in_scope(retriever, query, min_score=SCOPE_MIN_SCORE):
    """Decide whether a query is about this product corpus at all.

    Parameters
    ----------
    retriever : object
        The configured retriever. Only its semantic component is consulted.
    query : str
        The user's question.
    min_score : float, optional
        Cosine below which the query is treated as out of scope. Default is
        :data:`utils.SCOPE_MIN_SCORE`.

    Returns
    -------
    tuple of (bool, str)
        Whether to answer, and a short reason suitable for display.

    Notes
    -----
    Deterministic, and checked before the model is called, so an off-topic
    question costs no Groq quota. The prompt's scope rule is the backstop for
    queries that clear the threshold but still are not really about shopping.

    The score has to come from the semantic retriever directly. Neither fusion
    method produces a usable one: RRF emits ``1 / (60 + rank)``, so its top
    score is ``1/61`` whether the match is perfect or worthless, and weighted
    fusion min-max normalizes, which maps the top result to ``1.0`` by
    construction. Both discard the absolute scale this test needs.

    BM25 alone has no bounded score either, so in BM25-only mode the check is
    skipped and the query is allowed through. Failing open is deliberate:
    refusing everything would break that mode outright.
    """
    semantic = _semantic_retriever(retriever)
    if semantic is None:
        return True, "scope check skipped (no semantic retriever)"

    hits = semantic.search(query, k=1)
    if not hits:
        return False, "nothing retrieved"

    top = hits[0][1]
    if top < min_score:
        return (
            False,
            f"top match scored {top:.2f}, below the {min_score:.2f} scope threshold",
        )
    return True, f"top match scored {top:.2f}"


def build_context(rows, reviews=CONTEXT_REVIEWS, review_chars=CONTEXT_REVIEW_CHARS):
    """Format retrieved products into a prompt-ready context block.

    Parameters
    ----------
    rows : sequence of dict
        Product records, each with ``product_title``, ``source_category``,
        ``price``, ``avg_rating``, ``parent_asin``, and ``doc_text``.
    reviews : int, optional
        Reviews to include per product. Default is 2.
    review_chars : int, optional
        Characters per review. Default is 180.

    Returns
    -------
    str
        The context block, products separated by blank lines.

    Notes
    -----
    Prices and ratings are stated explicitly, including when absent, because a
    model that cannot see "price not listed" will guess at one. That is exactly
    the failure measured on this corpus.

    Review text passes through :func:`redact` on the way in, so contact details
    reviewers volunteered never reach the prompt.
    """
    blocks = []
    for row in rows:
        price = (
            f"${row['price']:,.2f}"
            if pd.notna(row.get("price"))
            else "price not listed"
        )
        rating = (
            f"{row['avg_rating']}/5 stars"
            if pd.notna(row.get("avg_rating"))
            else "no rating"
        )
        block = (
            f"Product: {row['product_title']}\n"
            f"ASIN: {row['parent_asin']} | Category: {row['source_category']} | "
            f"{price} | {rating}"
        )

        text = row.get("doc_text") or ""
        if "\nReviews:\n" in text:
            lines = []
            for line in text.split("\nReviews:\n", 1)[1].split("\n- ")[:reviews]:
                # Redact before truncating. The other order can cut an address
                # in half, leaving a fragment the pattern no longer matches.
                line = redact(line.lstrip("- ").strip())
                if line:
                    lines.append(f"  - {line[:review_chars]}")
            if lines:
                block += "\nCustomer reviews:\n" + "\n".join(lines)
        blocks.append(block)
    return "\n\n".join(blocks)


class RAGPipeline:
    """Retrieval-augmented generation over the product corpus.

    Parameters
    ----------
    retriever : object
        Any retriever exposing ``search(query, k) -> [(parent_asin, score)]``.
    llm : langchain_core.language_models.BaseChatModel or None, optional
        Chat model. None builds one from ``utils.LLM_MODEL``.
    prompt : str, optional
        Prompt variant name. Default is ``prompts.DEFAULT_PROMPT``.
    model_name : str, optional
        Recorded on each answer for provenance.
    retriever_name : str, optional
        Recorded on each answer for provenance.
    use_web_search : bool, optional
        Append live web results when the query warrants them. Default False,
        because most queries gain nothing and Tavily's free tier is limited.

    Notes
    -----
    Product metadata (35 MB) is shared across all pipelines in the process via
    ``load_product_metadata``, while document text is queried on demand for the
    handful of retrieved products, because that column alone is 296 MB and only
    a few rows are needed per query.
    """

    def __init__(
        self,
        retriever,
        llm=None,
        prompt=DEFAULT_PROMPT,
        model_name=LLM_MODEL,
        retriever_name="",
        use_web_search=False,
    ):
        """Assemble the pipeline. See the class docstring for parameters."""
        self.retriever = retriever
        self.llm = llm if llm is not None else get_llm(model_name)
        self.prompt = prompt
        self.model_name = model_name
        self.retriever_name = retriever_name or type(retriever).__name__
        self.use_web_search = use_web_search

    @classmethod
    def load(
        cls,
        retriever="hybrid",
        model=LLM_MODEL,
        prompt=DEFAULT_PROMPT,
        use_web_search=False,
        **kwargs,
    ):
        """Build a pipeline from named components.

        Parameters
        ----------
        retriever : {"bm25", "semantic", "hybrid"}, optional
            Which retriever to load. Default is ``"hybrid"``.
        model : str, optional
            Model identifier, as for :func:`llm.get_llm`.
        prompt : str, optional
            Prompt variant name.
        **kwargs
            Passed to the retriever's ``load``.

        Returns
        -------
        RAGPipeline
            A ready pipeline.

        Raises
        ------
        KeyError
            If `retriever` is not a known name.
        """
        if retriever not in RETRIEVERS:
            raise KeyError(
                f"Unknown retriever {retriever!r}. Available: {sorted(RETRIEVERS)}"
            )
        return cls(
            RETRIEVERS[retriever].load(**kwargs),
            llm=get_llm(model),
            prompt=prompt,
            model_name=model,
            retriever_name=retriever,
            use_web_search=use_web_search,
        )

    @property
    def metadata(self):
        """Product metadata, shared across all pipelines in this process."""
        return load_product_metadata()

    def retrieve(self, query, k=5):
        """Retrieve products and attach the fields the context needs.

        Parameters
        ----------
        query : str
            User query.
        k : int, optional
            Number of products. Default is 5.

        Returns
        -------
        list of dict
            Product records in rank order, including ``doc_text`` and ``score``.
        """
        hits = self.retriever.search(query, k=k)
        if not hits:
            return []

        asins = [asin for asin, _ in hits]
        quoted = ",".join(f"'{a}'" for a in asins)
        documents = dict(
            duckdb.execute(
                f"SELECT parent_asin, doc_text FROM read_parquet('{PRODUCTS_FILE}') "
                f"WHERE parent_asin IN ({quoted})"
            ).fetchall()
        )

        rows = []
        for asin, score in hits:
            if asin not in self.metadata.index:
                continue
            record = self.metadata.loc[asin].to_dict()
            record.update(
                parent_asin=asin, score=float(score), doc_text=documents.get(asin, "")
            )
            rows.append(record)
        return rows

    def answer(self, query, k=5):
        """Run the full pipeline for one query.

        Parameters
        ----------
        query : str
            User query.
        k : int, optional
            Products to retrieve and place in the context. Default is 5.

        Returns
        -------
        RAGAnswer
            The generated answer with its sources and timings.

        Notes
        -----
        The scope check runs before retrieval, not after, so an off-topic query
        skips both the BM25 scan and the model call. It costs one encode plus a
        top-1 FAISS lookup, a few milliseconds against a generation of roughly
        one second.
        """
        started = time.perf_counter()

        allowed, scope_reason = in_scope(self.retriever, query)
        if not allowed:
            return RAGAnswer(
                query=query,
                answer=OUT_OF_SCOPE_ANSWER,
                model=self.model_name,
                prompt=self.prompt,
                retriever=self.retriever_name,
                scope_reason=scope_reason,
                retrieval_s=round(time.perf_counter() - started, 2),
            )

        rows = self.retrieve(query, k=k)
        retrieval_s = time.perf_counter() - started

        if not rows:
            return RAGAnswer(
                query=query,
                answer="No products matched that query.",
                model=self.model_name,
                prompt=self.prompt,
                retriever=self.retriever_name,
                retrieval_s=round(retrieval_s, 2),
            )

        context = build_context(rows)

        # Appended as a separate labelled block, never merged into the product
        # context, so web claims stay distinguishable from review claims.
        web = search_block(query, rows) if self.use_web_search else ""
        if web:
            context = f"{context}\n\n{web}"

        system, user = get_prompt(self.prompt, context=context, question=query)

        started = time.perf_counter()
        response = self.llm.invoke([("system", system), ("human", user)])
        generation_s = time.perf_counter() - started

        return RAGAnswer(
            query=query,
            answer=response.content.strip(),
            sources=[
                {
                    key: row[key]
                    for key in (
                        "parent_asin",
                        "product_title",
                        "source_category",
                        "price",
                        "avg_rating",
                        "score",
                    )
                }
                for row in rows
            ],
            model=self.model_name,
            prompt=self.prompt,
            retriever=self.retriever_name,
            context_chars=len(context),
            used_web_search=bool(web),
            retrieval_s=round(retrieval_s, 2),
            generation_s=round(generation_s, 2),
        )


def main():
    """Answer one query from the command line."""
    parser = argparse.ArgumentParser(description="Run the RAG pipeline.")
    parser.add_argument("--query", required=True)
    parser.add_argument("--retriever", default="hybrid", choices=sorted(RETRIEVERS))
    parser.add_argument("--model", default=LLM_MODEL)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--web-search",
        action="store_true",
        help="append live web results when the query asks for current information",
    )
    args = parser.parse_args()

    pipeline = RAGPipeline.load(
        retriever=args.retriever,
        model=args.model,
        prompt=args.prompt,
        use_web_search=args.web_search,
    )
    result = pipeline.answer(args.query, k=args.k)

    print(f"\n{'=' * 78}")
    print(f"{result.retriever} + {result.model} + {result.prompt} prompt")
    print(
        f"context {result.context_chars:,} chars (~{result.context_chars // 4:,} "
        f"tokens) | retrieval {result.retrieval_s}s | generation "
        f"{result.generation_s}s"
    )
    print("=" * 78)
    print(f"\n{result.answer}\n")
    print("Sources:")
    for i, source in enumerate(result.sources, start=1):
        price = f"${source['price']:,.2f}" if pd.notna(source["price"]) else "no price"
        print(
            f"  {i}. [{source['source_category']:<11}] {price:>10}  "
            f"{str(source['product_title'])[:52]}"
        )


if __name__ == "__main__":
    main()
