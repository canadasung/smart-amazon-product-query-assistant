# Final Discussion

Corpus: 231,568 products from 6,753,220 reviews, spanning Appliances and Video
Games. Pipeline in `src/`, app in `app/app.py`, 115 tests, `ruff` clean.

---

## Step 1: Improve Your Workflow

### Dataset Scaling

**Products used: 231,568**, against a minimum requirement of 10,000. No sampling
is applied; the full contents of both category files are indexed.

| Category | Products | Reviews |
|---|---|---|
| Video Games | 137,249 | 4.6M |
| Appliances | 94,319 | 2.1M |
| **Total** | **231,568** | **6,753,220** |

Scaling was not a matter of raising a sample size. It required engineering
changes that are documented under Step 2 below, since **scale is the additional
feature chosen for this milestone**.

Both indexes are built from this corpus:

```
tokenized_corpus.parquet   200 MB    BM25
faiss.index                339 MB    semantic, 231,568 x 384 float32
```

Adding a further category is a configuration change:

```bash
python src/download_data.py --categories Appliances Video_Games Software
```

Per-category intermediates are cached, so only the new category is downloaded
and merged. The combined stage always rebuilds, because its contents depend on
the full category list.

### LLM Experiment

Full outputs are in
[final_model_comparison.md](final_model_comparison.md), regenerated with
`python src/evaluate.py --mode compare`.

#### Models compared

| Model | Family | Size | Served by |
|---|---|---|---|
| `llama-3.3-70b-versatile` | Llama 3.3 | 70B | Groq |
| `openai/gpt-oss-20b` | GPT-OSS | 20B | Groq |

Deliberately different **families**, not two sizes of one model, so the result
says something about model choice rather than only about scale. Both are served
by Groq through one API key, so the client code, temperature, and transport are
identical and the model is genuinely the only variable.

A third model, `llama3.1:8b` via Ollama, was also tested locally. It is discussed
below because it produced the clearest failure of the three.

#### Method

Retrieval runs **once per query** and the resulting context is passed to every
model unchanged. Calling each pipeline separately would retrieve twice; that is
deterministic here and would produce the same text, but reusing a single context
makes "identical retrieved context" a property of the code rather than an
assumption. Temperature is 0 for both.

Five queries spanning all three difficulty tiers.

#### Prompt used

The `grounded` variant from `src/prompts.py`, verbatim:

```
You are an Amazon shopping assistant. Answer using ONLY the products listed in
the context below.

Rules:
1. Recommend at most 3 products, referring to each by its exact title.
2. Every claim about price, rating, platform, or features must come from the
   context. Never estimate or infer a value that is not shown.
3. If a product violates a constraint the user stated (price, platform, who it
   is for), exclude it and say which constraint it failed.
4. If a product's price is not listed, say so rather than guessing whether it
   fits a budget.
5. If nothing in the context fits, say so plainly. Never invent a product.
6. Ground recommendations in what reviewers actually said.
7. If a WEB SEARCH RESULTS block is present, treat it as live but less reliable
   than the reviews. Say explicitly when a fact comes from the web, and if a web
   price differs from the listed price, report both rather than replacing one
   with the other.
```

#### Results

Both hosted models stayed grounded on all five queries. No fabricated products
appeared, and every price cited matched the context. The difference was in
**form and instruction-following**, not accuracy.

Representative example, Q7 (`quiet dishwasher for a small apartment under $400`),
identical five products in context:

**`llama-3.3-70b-versatile`** (0.67 s, 677 chars) produced prose: three
recommendations with review evidence, then

> I excluded the Sunbeam DWSB3607WW Portable Countertop Dishwasher and the
> ROVSUN Portable Countertop Dishwasher **because their prices are not listed**.

**`openai/gpt-oss-20b`** (1.05 s, 1,027 chars) produced a markdown comparison
table with columns for price, rating, quiet-review evidence, and small-apartment
suitability. Richer per-product evidence, and genuinely easier to scan.

But it **omitted the exclusions entirely**. Rule 3 asks for the constraint each
rejected product failed; gpt-oss simply did not mention the two unpriced
products. Llama followed the rule on every query.

| | `llama-3.3-70b` | `gpt-oss-20b` |
|---|---|---|
| Grounded (no invented facts) | yes | yes |
| Follows rule 3 (state exclusions) | **yes** | **no** |
| Output style | prose | markdown tables |
| Evidence per product | moderate | richer |
| Mean latency | **0.87 s** | 1.20 s |
| Latency range | 0.67 to 1.10 s | 1.00 to 1.45 s |

Two further observations worth recording:

- **gpt-oss spends completion tokens on internal reasoning.** A two-word answer
  consumed 41 completion tokens, 31 of them reasoning. Its effective free-tier
  quota is therefore lower than the published token limits suggest.
- **gpt-oss emits typographic characters** (smart quotes, non-breaking hyphens
  such as `Built‑in`) that can complicate downstream text handling.

#### The local model, and why size mattered

`llama3.1:8b` run locally on identical context produced correct-looking
recommendations with **fabricated justifications**. It claimed a **$370**
dishwasher was "above the $400 budget", and that a **$19.99** game was "above
your budget" when the real disqualifier was its Xbox platform. Both statements
contradicted the context in its own prompt.

This is the finding that shaped the whole design: in RAG the failure mode is
rarely poor prose, it is **confident wrong facts**. It is also why the app
displays a Sources panel, so any claim can be checked against what the model was
actually given.

#### Which model I chose, and why

**`llama-3.3-70b-versatile` remains the default.** It is 27% faster, follows the
prompt rules more reliably, and its exclusion statements are the feature that
makes constraint handling verifiable rather than implied.

`gpt-oss-20b` is retained as the comparison model and is selectable in the app.
Its tabular output is arguably better for a user scanning options, so it is a
reasonable choice for a UI that wants comparison tables. It is the weaker choice
where instruction-following matters, which is the case here.

No pipeline change was required, since the winner was already the default.

---

## Step 2: Additional Feature

**Option 3: Scale to at least 100k products.** Implemented at **231,568**.

**Option 2 (Tool Integration) was also implemented** in Milestone 2 and is
described at the end of this section.

### What scale actually required

Naive approaches break well before 231,568 products. Five changes were needed,
each documented with the measurement that forced it in
[docs/design-decisions.md](../docs/design-decisions.md).

**1. Streaming ingest instead of loading.** The raw files total 1.16 GB of
JSONL. `pandas.read_json(lines=True)` builds every row as Python objects first.
DuckDB streams them instead:

```
count(*) over 886 MB of reviews    0.4 s, 380 MB peak RSS
join 2.1M reviews to 94k products  0.9 s, 441 MB peak RSS
```

Peak memory stays near 400 MB against 1.16 GB of input.

**2. Per-category caching with schema-aware invalidation.** Each category's
downloads and merges are cached independently, so adding a category
re-downloads only that category. `_needs_build()` checks a cached Parquet's
**columns and their types**, not merely its existence. Types matter: `price` was
once silently written as a string, which broke numeric filtering without
changing any column name.

**3. Corpus fingerprinting.** At this scale a rebuild is expensive enough that
silently searching a stale index is a realistic failure. Each index embeds
`categories@n_products#doc_text_sha` and refuses to load on a mismatch. The
content hash is order-independent and costs 1.5 seconds against the 40 minutes
it protects.

**4. Validation before the expensive stage.** `validate_corpus()` asserts
uniqueness, non-empty documents, absent `nan` fields, and category presence
before writing, turning a 45-minute discovery loop into a 1-second one. It found
two real bugs on its first run.

**5. Memory discipline in serving.** The BM25 index alone occupies 4.1 GB in
RAM. The app therefore loads only 41 MB of display metadata eagerly and fetches
document text on demand by point lookup; and `RAGPipeline` shares one metadata
table across all cached pipelines, since the app can hold 27 combinations and a
per-instance copy would duplicate up to 1.0 GB.

### Results at scale

| Operation | Scale | Cost |
|---|---|---|
| Download and build corpus | 231,568 products | ~5 min |
| BM25 index | 231,568 documents | ~35 s |
| FAISS index | 231,568 x 384 | ~40 min |
| BM25 query | full corpus | 45 to 890 ms |
| Semantic query | full corpus | ~5 ms plus encoding |
| Full RAG answer | k=5 | 1.5 to 2.5 s |

### Also implemented: Option 2, tool integration

`src/tools.py` adds Tavily web search for the two things a fixed 2023 snapshot
cannot answer: current price and availability, and price at all for the roughly
half of products where it is null.

**Three example queries:**

| Query | Searched? | Why |
|---|---|---|
| `current price of COSTWAY portable countertop dishwasher` | yes | recency language |
| `is the ROVSUN ice maker still available` | yes | recency language |
| `quiet dishwasher for a small apartment` | **no** | corpus answers it; no quota spent |

**Did it improve results?** Yes, on exactly the queries it targets. Asked
`what is the current price of a portable countertop dishwasher`:

- *Without* the tool, the model reported 2023 corpus prices as "the current
  prices". Factually wrong, from a correctly functioning pipeline.
- *With* it: "According to the context, the prices are $201.00, $189.99,
  $220.00. **From the web**, the typical price is said to be $799, ranging from
  approximately $290 to $909, **according to https://www.lowes.com/**. However,
  these web prices may differ from the listed prices in the context."

Two sources, two attributions, and the discrepancy surfaced rather than silently
resolved.

The design constraint worth noting: web results go in a **separate labelled
block**, never merged into the product context. The guarantee that makes the
system trustworthy is that any claim can be checked against the Sources panel,
and that panel lists corpus products. A web price merged into the product blocks
would be unsupportable there. Rationale in
[docs/rag-concepts.md](../docs/rag-concepts.md) Part 8.

---

## Step 3: Improve Documentation and Code Quality

### Documentation Update

`README.md` was rewritten rather than amended. The previous version described
the original project: 94,319 Appliances products, a conda environment that does
not exist here, and links to files not in this repository.

It now covers accurate setup, a corrected mermaid workflow diagram, usage
examples for every module, the evaluation workflow, and the web-search feature.
The old diagram contained a `Map Indices to doc_ids` step describing an
architecture deliberately removed in Milestone 1; publishing a diagram of a
rejected design would have been worse than having none.

Four documents were added under `docs/`, written as learning notes with every
figure measured rather than quoted:

| Document | Covers |
|---|---|
| `query-walkthrough.md` | One query traced through all four modes |
| `retrieval-concepts.md` | BM25, semantic search, hybrid fusion from first principles |
| `rag-concepts.md` | The four RAG stages, context building, prompts, tools |
| `design-decisions.md` | Eleven decisions with the measurement behind each |

### Code Quality Changes

| Checklist item | Status |
|---|---|
| No hardcoded file paths | **Pass.** Every path derives from `utils.REPO_ROOT`, anchored via `Path(__file__).resolve().parents[1]` |
| No API keys in source | **Pass.** `.env` plus `python-dotenv`, `.env` gitignored, `.env.example` committed with empty values |
| All functions have docstrings | **Pass.** 101 of 101, NumPy style |
| Environment file current | **Pass.** `environment.yml` and `requirements.txt` agree |
| Repository clean | **Pass.** 37 tracked files; 4.8 GB of rebuildable artifacts gitignored |

Specific cleanups made during this milestone:

- **Removed `langchain-community`**, which is sunset upstream and had zero
  imports. Added `langchain-ollama`, `ruff`, and `pytest`, which were used but
  undeclared.
- **Added `pyproject.toml`** with pinned ruff configuration. Without it, lint
  results depended on whichever ruff was on `PATH`, and two versions disagreed
  about import ordering.
- **Fixed a segfault in the app.** PyArrow's default mimalloc allocator crashes
  in `mi_thread_init` when an Arrow compute kernel first runs on a Streamlit
  worker thread, which is where every query executes. Diagnosed from the macOS
  crash report and fixed by selecting the system allocator before import.
- **Made `--query` search rather than rebuild** on `bm25.py` and `semantic.py`.
  Previously a query triggered a full rebuild, which for `semantic.py` meant a
  40-minute re-embed that also overwrote the index.
- **115 tests**, covering the parts that fail silently: tokenization, document
  construction, corpus invariants, fusion arithmetic, staleness guards, and tool
  gating. No network required; they run in under 4 seconds.

---

## Step 4: Cloud Deployment Plan

Assumes AWS. The design is shaped by one measurement above all others: **the
BM25 index occupies 4.1 GB of RAM**, which dominates the instance sizing
decision.

### 1. Data Storage

| Artifact | Size | Where | Why |
|---|---|---|---|
| Raw downloads (`.jsonl.gz`) | 1.2 GB | **S3**, Glacier Instant Retrieval | Written once, read only on a full rebuild. Cheapest durable tier that still allows a same-day rebuild. |
| Processed Parquet | 2.9 GB | **S3 Standard**, partitioned by category | Rebuildable but expensive to regenerate. DuckDB and PyArrow read Parquet from S3 directly, so the merged files need never land on the instance. |
| FAISS index | 339 MB | **S3**, pulled to instance local disk at boot | Must be memory-resident to serve. Small enough to download in seconds. |
| BM25 tokenized corpus | 200 MB | **S3**, pulled at boot | Same. |
| Corpus manifest | 224 B | **S3**, alongside the indexes | The fingerprint that makes a stale index detectable. It must travel with them or the guard is disabled. |

The manifest point is not incidental. The existing guard raises when an index
does not match the corpus; in a deployment where instances pull artifacts
independently, that check is what prevents a half-updated fleet from serving
inconsistent results.

### 2. Compute

**Where the app runs.** Containerized Streamlit on **ECS Fargate**, behind an
Application Load Balancer. Fargate avoids managing EC2 hosts, and the workload
is a long-lived web process rather than a request-response function, which rules
out Lambda: cold-starting a 4.1 GB index per invocation is not viable.

Sizing is set by memory, not CPU:

```
BM25 index          4.1 GB
FAISS index         0.8 GB
MiniLM              0.25 GB
app + metadata      0.5 GB
------------------------------
                    ~5.7 GB   ->  8 GB task, 2 vCPU
```

**Concurrency.** Streamlit holds per-session state, so the ALB must use sticky
sessions. Each task serves several concurrent users comfortably, since a query
costs 45 to 890 ms of CPU and the rest is waiting on the LLM API. Scale
horizontally on request count rather than CPU, because the bottleneck is memory
per task, not compute.

The important consequence of the 4.1 GB figure: **each task carries a full copy
of the index**, so scaling out is expensive. Two mitigations, in order of
preference:

1. **Replace `rank_bm25` with a sparse-matrix implementation.** The 4.1 GB is
   mostly Python dict overhead in `doc_freqs`. A SciPy CSR matrix would cut this
   by an order of magnitude and is the single highest-value optimization
   available.
2. **Move retrieval behind its own service**, so app tasks stay small and
   several share one retrieval task. More moving parts; worth it only past a few
   tasks.

**LLM inference: API, not self-hosted.** Groq already serves a 70B model at
0.87 s mean latency. Self-hosting the equivalent needs an A100-class instance at
roughly $3 per hour whether or not anyone is querying, against per-token pricing
that is near zero at this traffic level. The one condition that would flip this
is a data-residency requirement forbidding prompts leaving the account, since
prompts contain review text.

Rate limits become the real constraint in production, so add a **request queue
with backoff**, and **cache answers keyed by `(query, corpus_fingerprint,
model, prompt)`** in ElastiCache or DynamoDB. Repeated queries are common in
product search, and the fingerprint in the key means a corpus rebuild
invalidates the cache automatically rather than serving stale answers.

### 3. Streaming and Updates

The current pipeline is batch: download, merge, build, index. Production needs
new products and new reviews to arrive without a 40-minute rebuild.

**Incremental ingest.** New reviews land in S3 as Parquet partitioned by
category and date. A scheduled job (EventBridge plus AWS Batch, since a Lambda's
15-minute ceiling is too tight) merges the new partitions and rebuilds
`doc_text` only for products whose reviews changed.

**Incremental indexing** is where the two retrievers diverge sharply:

- **FAISS supports incremental adds.** `index.add()` appends new vectors without
  touching existing ones, so a new product costs one embedding, not 40 minutes.
  Deletions need `IndexIDMap` with `remove_ids`, or periodic compaction.
- **BM25 does not, meaningfully.** Its IDF statistics depend on the whole
  corpus, so adding documents shifts every score. In practice: accept slightly
  stale IDF between nightly full rebuilds (35 seconds at this scale, so cheap),
  or move to OpenSearch, which maintains these statistics incrementally and is
  the natural answer if update frequency becomes the dominant requirement.

**Keeping it consistent.** The corpus fingerprint is what makes this safe. A
rebuild writes a new manifest; tasks compare theirs on load and refuse to serve
a mismatch. Deployment becomes: build artifacts, upload to a versioned S3
prefix, then roll tasks so no instance ever mixes an old index with a new corpus.

**Monitoring.** Track retrieval latency, LLM latency and error rate, and
answer-level signals. The existing feedback CSV becomes a DynamoDB table, giving
a relevance signal over time; the sources panel means a flagged answer can be
audited against exactly what the model was given, which is the property that
makes production debugging tractable at all.
