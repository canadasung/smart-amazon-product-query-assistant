# Smart Amazon Product Query Assistant

Natural-language product search over 231,568 Amazon products and 6.75 million
customer reviews. Ask a question in plain English, get an answer grounded in
what reviewers actually wrote, with the exact sources shown alongside it. This is a from-scratch rebuild and expansion of a
[UBC MDS DSCI 575 team project](https://github.com/canadasung/ubc-dsci575-smart-amazon-product-query-assistant).

Concept example:

```
Query: "quiet dishwasher for a small apartment under $400"

  BM25       -> tokenizes to [quiet, dishwasher, small, apartment, 400].
                "under" is a stopword, "$400" becomes the bare number 400.
  Semantic   -> no dimension of a 384-vector means "price ceiling",
                so the constraint dissolves into the embedding.
  Hybrid     -> fuses both. Better products, still no constraint checking.
  RAG        -> "I excluded the Sunbeam and the ROVSUN because their prices
                 are not listed." Reads the reviews. Applies the budget.
```
### Default view of the web app at initial run
![Default view of the Amazon Product Search web app](docs/images/amz-query-demo0.png)

## What is different from the original project

1. **All artifacts are Parquet.** `pickle.load()` executes arbitrary
   code while unpickling and breaks across library versions. See
   [security-pickle](https://huggingface.co/docs/hub/en/security-pickle).
2. **Multi-category corpus.** Appliances plus Video Games, with any of the
   dataset's 34 categories selectable at build time. Adding a category
   re-downloads only that category.
3. **Staleness guards.** Each index stores a fingerprint of the corpus it was
   built from, `categories@n_products#doc_text_sha`, and refuses to load if it no
   longer matches. The content hash is the part that catches an edit to document
   construction, which leaves the category list and product count identical and
   would otherwise go undetected. Rebuilding the FAISS index takes about 25 minutes;
   hashing the corpus takes 1.5 seconds.
4. **Corpus validation and unit tests.** `validate_corpus()` checks invariants
   before the expensive indexing stages run, and caught two real bugs on its
   first run. 146 tests run in under 4 seconds with no network.
5. **Hybrid retrieval with two fusion methods**, Reciprocal Rank Fusion and
   weighted score normalization.
6. **Live web search** for what a fixed 2023 snapshot cannot answer, gated so
   it runs only when the question needs it.
7. **Two hosted models compared on identical context**, plus a local option
   with no quota.
8. **Scope gating and PII redaction.** Off-topic questions are refused on the
   retrieval score before the model is called, so they cost no quota, and
   contact details reviewers volunteered are stripped from review text before it
   reaches the prompt, so the model never receives them.

## Documentation

Written as learning notes. Every figure in them was measured on the real corpus.

| Document | What it covers |
|---|---|
| [docs/query-walkthrough.md](docs/query-walkthrough.md) | One query traced end to end through all four modes. **Start here.** |
| [docs/retrieval-concepts.md](docs/retrieval-concepts.md) | How BM25, semantic search, and hybrid fusion work, from first principles |
| [docs/rag-concepts.md](docs/rag-concepts.md) | The four RAG stages, context building, prompt design, and what RAG cannot fix |
| [docs/design-decisions.md](docs/design-decisions.md) | Why the pipeline is built this way, with the measurement behind each choice |
| [docs/amazon-reviews-2023.md](docs/amazon-reviews-2023.md) | The dataset itself: per-category sizes, schemas, and five data traps |

Evaluation reports and discussion are in [results/](results/):

| Report | Contents |
|---|---|
| [milestone1_discussion.md](results/milestone1_discussion.md) | BM25 versus semantic, with per-query analysis |
| [milestone2_discussion.md](results/milestone2_discussion.md) | Model choice, prompt variants, RAG evaluation |
| [final_discussion.md](results/final_discussion.md) | Scaling, model comparison, and the cloud deployment plan |

## How it works

```mermaid
flowchart TD
    Q["User query"] --> R{"Retriever"}

    R -->|BM25| B["BM25Search<br/>tokenize, score all 231,568"]
    R -->|Semantic| S["SemanticSearch<br/>encode to 384-d, FAISS search"]
    R -->|Hybrid| H["HybridSearch<br/>200 candidates from each,<br/>fuse by 1/(60+rank)"]

    B --> K["top-k as (parent_asin, score)"]
    S --> K
    H --> K

    K --> SEARCH["Search tab<br/>ranked product cards"]

    K --> D["Fetch doc_text for k products<br/>DuckDB point lookup"]
    D --> C["build_context()<br/>title, metadata,<br/>2 reviews at 180 chars"]
    C --> P["get_prompt()<br/>baseline / grounded / concise"]
    P --> L["LLM<br/>Groq 70B or local Ollama"]
    L --> A["RAG tab<br/>answer above its sources"]

    style SEARCH fill:#e8f4ea
    style A fill:#e8eef8
```

Retrieval narrows 231,568 products to 5. The model reasons about those 5. It
never sees the rest of the corpus, and it cannot recover a product that
retrieval missed.

**Why two stages.** The corpus is roughly 182 million tokens, 1,385 times larger
than the model's 131,072-token window, and would take about 2.4 hours to process
per query. Retrieval is cheap and shallow enough to look at everything; the model
is expensive and deep enough to reason about a handful.

## Project structure

```
src/
  utils.py            paths, config, tokenizer, corpus manifest and fingerprint
  download_data.py    download, merge, build documents, validate the corpus
  bm25.py             BM25 retrieval
  semantic.py         MiniLM embeddings plus FAISS
  hybrid.py           RRF and weighted fusion
  llm.py              model access, Groq or local Ollama
  prompts.py          three prompt variants
  rag_pipeline.py     retrieve -> context -> prompt -> generate
  tools.py            Tavily web search, gated and provenance-separated
  evaluate.py         generates the evaluation reports

app/app.py            Streamlit app, Search and RAG tabs
tests/                146 tests, no network required
notebooks/            exploration.ipynb, milestone2_rag.ipynb
docs/                 concept and design documentation
results/              evaluation reports and discussion
data/queries.csv      the 10-query evaluation set (tracked)
data/raw/             downloads, gzipped, gitignored
data/processed/       derived artifacts, gitignored
```

## Installation

Retrieval needs **no API keys**. The RAG features need one.

```bash
git clone https://github.com/canadasung/smart-amazon-product-query-assistant.git
cd smart-amazon-product-query-assistant

conda env create -f environment.yml
conda activate smart-amazon-query-assist
```

`requirements.txt` is the pip and uv mirror if you prefer those.

### Build the corpus and indexes

```bash
python src/download_data.py     # download, merge, build documents
python src/bm25.py              # tokenized corpus
python src/semantic.py          # FAISS index
```

Measured on an M4 MacBook Air (24 GB, fanless) at 231,568 products:

| Stage | First run | Re-run with raw files cached |
|---|---|---|
| `download_data.py` | ~5 min, most of it the 1.2 GB download | ~35 s |
| `bm25.py` | ~35 s | ~35 s |
| `semantic.py` | **~23 min on `mps`** | same, it always re-embeds |

`semantic.py` dominates, and its cost depends on hardware more than anything
else. It prints the device it chose (`on mps`, `on cuda`, or `on cpu`). **CPU is
about 2.1x slower**, so budget closer to 50 minutes without a GPU. On a fanless
Mac expect throughput to fall as the run heats up: this run started at 3.18
batches/s and finished at 1.54 s/batch.

The progress bar goes to the terminal. Piping to a file hides it, so a redirected
run looks frozen for 20+ minutes even though it is working.

Downloads about 1.2 GB, kept gzipped, and produces roughly 2.9 GB of derived
artifacts. Nothing under `data/` is committed; everything is rebuildable.

A fast smoke test that finishes in about a minute:

```bash
python src/download_data.py --limit 2000 && python src/bm25.py && python src/semantic.py
```

Other categories:

```bash
python src/download_data.py --categories Software Video_Games
```

Names must match the dataset's file naming and are validated before any download
starts, with suggestions for typos. `utils.VALID_CATEGORIES` lists all 34.

### API keys, for the RAG features

```bash
cp .env.example .env      # then fill in the keys
```

| Variable | Required for | Get it at |
|---|---|---|
| `GROQ_API_KEY` | RAG pipeline | [console.groq.com/keys](https://console.groq.com/keys) |
| `TAVILY_API_KEY` | *Optional*, web-search tool | [tavily.com](https://tavily.com/) |

**One Groq key covers both models.** The primary generator is
`llama-3.3-70b-versatile`; the comparison model is `openai/gpt-oss-20b`. The
`openai/` prefix names the model's origin: GPT-OSS is OpenAI's
open-weights model served by Groq, so no OpenAI account is involved.

Verify before building on it:

```bash
python src/llm.py --all
```

**Optional local model**, no key and no quota. Groq's free tier allows roughly 80
RAG calls per day at this project's context sizes, so iterate locally and save
quota for final runs:

```bash
ollama pull llama3.1:8b
```

## Running it

```bash
streamlit run app/app.py
```

Two tabs: **Search** (retrieval only, with category and price filters) and
**RAG** (ask a question, get an answer above its sources).

### Search tab

Ranked products with the fused score, star rating, price, and the most helpful
reviews. Thumbs up and down write relevance judgements to a local CSV.

![Search tab showing ranked results for 'small and cheap ovens', with hybrid retrieval, fusion method, and category and price filters in the sidebar](docs/images/amz-query-demo1.png)

### RAG tab

The generated answer sits above the exact products the model was given. The
caption under the answer records which retriever, model, and prompt produced it,
the context size, and the retrieval and generation times, so any answer can be
traced back to how it was made.

![RAG tab answering 'quiet dishwasher for a small apartment under $400'. The answer cites prices and a review quote, and the Sources section lists the five products given to the model](docs/images/amz-query-demo2.png)

Note the line under the web-search checkbox: it reports the gate's decision
before you generate, here **"will not search (the corpus can answer this without
web results)"**.

> After editing anything under `src/`, restart the Streamlit server. Streamlit
> re-executes the main script on every rerun but does not re-import modules that
> are already loaded, so edits to imported modules are otherwise invisible.

From the command line:

```bash
python src/bm25.py         --query "portable ice maker countertop"
python src/semantic.py     --query "something to keep drinks cold in a dorm room"
python src/hybrid.py       --query "quiet dishwasher under 400 dollars"
python src/rag_pipeline.py --query "co-op switch game for my 8 year old under \$40"

python src/rag_pipeline.py --query "..." --retriever semantic --prompt concise
python src/rag_pipeline.py --query "..." --model ollama:llama3.1:8b
```

`--query` searches the saved index. Add `--build` to rebuild first.

## Evaluation

```bash
python src/evaluate.py                  # retrieval and RAG reports, ~2 min
python src/evaluate.py --mode compare   # two models on identical context, ~1 min
```

Writes [results/milestone1_retrieval_comparison.md](results/milestone1_retrieval_comparison.md)
and [results/milestone2_rag_evaluation.md](results/milestone2_rag_evaluation.md).
Rerun after changing a prompt or retriever and the tables regenerate, so the
evaluation stays reproducible.

The headline finding: **BM25 and semantic search share only 0.2 of their top 5
results on average** across the 10-query set. They are almost entirely
complementary, which is the empirical case for hybrid retrieval.

### Model comparison

`--mode compare` retrieves **once per query** and sends the identical context to
both models, so the model is the only variable.

| Model | Grounded | Follows exclusion rule | Mean latency |
|---|---|---|---|
| `llama-3.3-70b-versatile` | yes | **yes** | **0.87 s** |
| `openai/gpt-oss-20b` | yes | no | 1.20 s |

Both stayed grounded across five queries. Llama is the default: 27% faster, and
it reliably states which constraint each rejected product failed. GPT-OSS
produces richer markdown comparison tables but omitted the exclusions the prompt
asked for. Full outputs in
[final_model_comparison.md](results/final_model_comparison.md).

## Optional: live web search

The corpus is a fixed 2023 snapshot, so it cannot answer questions about current
price or availability, and `price` is null for about half of all products.
`src/tools.py` adds a Tavily web-search tool for exactly those gaps.

```bash
python src/tools.py --query "current price of COSTWAY countertop dishwasher"
python src/rag_pipeline.py --query "..." --web-search
```

In the app, tick **"Add live web search when the question needs it"** in the RAG
tab. It is disabled unless `TAVILY_API_KEY` is set.

**It is gated.** A search runs only when the question contains
recency language (`current`, `still available`, `discontinued`, a year), or asks
about price when the retrieved products have none. Ordinary queries such as
`quiet dishwasher for a small apartment` never trigger it, so the free tier is
spent only where it buys something. The form shows which decision was made
before you generate.

**Web results are kept separate from review evidence.** They go into a distinct
labelled block, and the prompt requires the model to attribute them as web
sources and to report both values when a web price differs from the listed one.
Measured on a live query:

> According to the context, the prices are $201.00, $189.99, $220.00.
> **From the web**, the typical price is said to be $799, ranging from
> approximately $290 to $909, **according to https://www.lowes.com/**...
> However, these web prices may differ from the listed prices in the context.

That separation matters because the Sources panel lists corpus products only. A
web claim cannot be checked against it, so the answer says where it came from,
and the app shows a notice when an answer contains live results.

Rationale in [docs/rag-concepts.md](docs/rag-concepts.md) Part 8 and
[docs/design-decisions.md](docs/design-decisions.md) section 11.

## Testing and linting

```bash
pytest tests/ -q                 # 146 tests, under 4 seconds
ruff check src/ tests/ app/
ruff format --check src/ tests/ app/
```

Tests cover the parts that fail silently: tokenization, document construction,
corpus invariants, fusion arithmetic, the staleness guards, and the safety
gates. Generation is deliberately untested, since a live model call needs the
network; use `python src/llm.py --all` for that.

## Data source

[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) (McAuley Lab,
UCSD), also on
[HuggingFace](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023).
34 categories, each with a review file and a metadata file, joined on
`parent_asin`.

Three traps worth knowing, all measured and documented in
[docs/design-decisions.md](docs/design-decisions.md):

- **`price` is null for about half of all products.** Formatted naively it
  renders as the literal string `nan`, which BM25 then indexes as an ordinary
  searchable word.
- **`main_category` is not a usable category label.** Only 27% of products in
  the Appliances file are labelled "Appliances"; 45% say "Tools & Home
  Improvement".
- **`average_rating` is Amazon's site-wide figure**, which differs from the mean
  of the reviews in this dump by more than 0.1 for two thirds of products.

## License

See [MIT LICENSE](LICENSE).
