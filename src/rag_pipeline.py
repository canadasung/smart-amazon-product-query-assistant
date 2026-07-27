"""Retrieval-augmented generation over the Amazon product corpus.

Four stages, kept separate so each can be swapped or measured on its own:

    retrieve  ->  build context  ->  fill prompt  ->  generate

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
from utils import LLM_MODEL, PRODUCTS_FILE

# Reviews per product in the context. Documents hold up to 20, but generation
# quality did not need them and every extra review costs prompt tokens.
CONTEXT_REVIEWS = 2

# Characters per review in the context. Long enough to carry an opinion, short
# enough that five products stay near 600 tokens.
CONTEXT_REVIEW_CHARS = 180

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
    retrieval_s: float = 0.0
    generation_s: float = 0.0

    @property
    def elapsed_s(self):
        """Total time across retrieval and generation."""
        return round(self.retrieval_s + self.generation_s, 2)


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
                line = line.lstrip("- ").strip()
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
        """
        started = time.perf_counter()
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
