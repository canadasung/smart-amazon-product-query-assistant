# Design decisions

Why this pipeline is built the way it is. Each entry records a decision that
looks arbitrary without context, the problem it solves, and the measurement that
justified it. Figures come from the current corpus: Appliances plus Video Games,
231,568 products from 6,753,220 reviews.

---

## 1. Corpus fingerprinting, so a stale index cannot be searched silently

**Problem.** The FAISS index takes about 40 minutes to build. If the corpus is
rebuilt and the index is not, the app keeps answering queries from the old index.
Nothing crashes. Results are simply wrong, and confidently so.

**Decision.** `data/processed/corpus_manifest.json` records what the corpus
contains, and both indexes embed that fingerprint in their Parquet schema
metadata when they save. On load they compare, and **raise rather than return
wrong answers**:

```
RuntimeError: BM25 index was built from corpus 'Appliances@94319' but the
current corpus is 'Appliances+Video_Games@231568#f4b92853a3ba'.
```

**The fingerprint has two parts:** `categories@n_products#doc_text_sha`.

The first part catches an added or swapped category. It is not sufficient on its
own: editing `build_document` or `tokenize` rewrites every document while leaving
the category list and product count **identical**. We hit exactly this, and the
guard did not fire.

The second part is a **content hash** of all document text, which closes that
gap. A hash is a fixed-size value derived from arbitrary-size input, with two
properties that matter here: it is deterministic (same input, same output,
always), and any change to the input changes the output completely rather than
slightly. So comparing 12 characters answers "is this the same 296 MB of text?"

Two implementation details:

- **Order-independent.** Each document is hashed, the digests are sorted, then
  hashed together. Parquet row order is not guaranteed stable across rebuilds,
  and both indexes store their `doc_id` mapping explicitly, so a reordered
  corpus is not stale. An order-sensitive hash would trigger needless 40-minute
  rebuilds.
- **Truncated to 12 hex characters.** Collisions become probable only after
  roughly 16 million distinct corpora, against the few dozen this project will
  ever produce.

**Cost.** 1.5 seconds for 231,568 documents, against roughly 40 minutes to
re-embed a corpus you did not realise had changed.

---

## 2. Parquet everywhere, no pickle

**Problem.** The obvious way to persist a BM25 index is `pickle.dump`. Two things
are wrong with it. `pickle.load()` executes arbitrary code during
deserialization, and pickles break across library versions, so an index written
under one numpy may not load under the next.

**Decision.** Persist the **tokenized corpus** as Parquet and rebuild the BM25
index on load. FAISS uses its own native `write_index`, which is not pickle.

**Evidence.** Rebuilding `BM25Okapi` from a tokenized corpus takes about one
second per 94k documents. Pickling the index would save that second and cost a
version-fragile artifact that runs code when opened. Bad trade.

**Consequence.** LangChain's `FAISS.save_local` is not usable, because it writes
an `index.pkl` docstore and requires `allow_dangerous_deserialization=True` to
read it back. We use the `faiss` library directly, which the assignment lists as
its first option anyway.

---

## 3. `validate_corpus` runs before the expensive stages

**Problem.** A defect in document construction is not discovered until the corpus
has been built, indexed, and inspected. That is a 45-minute feedback loop.

**Decision.** Assert corpus invariants immediately after building and **before
writing**: unique `parent_asin`, no near-empty documents, no field rendered as
`nan`, every requested category present. All failures are reported together.

**Evidence.** It found two real bugs on its first run, both invisible to
inspection. See sections 6 and 7.

---

## 4. `doc_text` is a column, not a parallel list

**Problem.** The natural shape is two lists: document text, and the ids they
belong to. Retrievers then return integer positions that index into both.

That works until anything filters or reorders one list and not the other. The
lists silently desynchronize, and results point at the wrong products with
plausible-looking scores. Nothing raises.

**Decision.** `doc_text` is a column in `products.parquet`, on the same row as
`parent_asin`. Both retrievers return `(parent_asin, score)` rather than
positions, so identity travels with the text and cannot drift.

This also guarantees BM25 and semantic search index **byte-identical** text. If
each built its own documents, someone would eventually pass a different
`max_reviews` and the two indexes would describe different corpora, which would
quietly corrupt hybrid fusion.

---

## 5. `source_category`, because Amazon's own label is unusable

**Problem.** The metadata has a `main_category` field. It seems like the obvious
way to tell an Appliance from a Video Game.

**Evidence.** Of products in the **Appliances** file:

| `main_category` | share |
|---|---|
| Tools & Home Improvement | 45.3% |
| Appliances | 27.1% |
| Amazon Home | 14.8% |
| Industrial & Scientific | 5.9% |
| null | 5.0% |

**Only 27% are labelled "Appliances."** The field is unusable for filtering.

**Decision.** Record `source_category`, the dataset file the product came from,
as the authoritative label. `main_category` is kept as a softer "Department"
hint in the document text.

---

## 6. `TRY_CAST` on price, because one category poisons the column

**Problem.** Video Games contains 36 prices written as `"from 26.97"`. DuckDB
therefore types that whole column as JSON rather than a number. Unioning it with
Appliances (typed `double`) degraded the combined column to `large_string`.

Numeric filtering silently became impossible. `price < 400` cannot run on text,
which matters directly for queries like "under $400".

**Decision.** `TRY_CAST(m.price AS DOUBLE)` at the merge step. Unparseable
values become NULL, and `_field` then omits them.

**How it was found.** Not by inspection. `validate_corpus` flagged three
documents, and tracing them exposed the type problem underneath.

---

## 7. Missing values are checked on the rendered string, not just the type

**Problem.** `price` is null for about half of all products. Formatting it
unconditionally renders Python's float NaN as the string `nan`, so `Price: nan`
lands in half the corpus, where BM25 indexes it as an ordinary searchable word.
No tokenizer cleanup removes it, because `nan` looks exactly like a real word.

A type check (`isinstance(value, float) and pd.isna(value)`) fixes most of it.
It is not enough: three Video Games products carry the literal **string**
`"nan"` as their store name.

**Decision.** `_field` treats `nan`, `none`, `null`, `n/a`, and `na` as missing
regardless of type, while preserving genuine values like the store "nanyu" and
the brand "Nanoleaf".

---

## 8. One tokenizer, shared by indexing and querying

**Problem.** BM25 matches a tokenized query against a tokenized corpus. If the
two are tokenized even slightly differently, retrieval degrades **silently**. No
error is raised; results are just worse.

**Decision.** `utils.tokenize` is the single implementation, imported by the
index builder, the searcher, and the app.

**Evidence for the cleaning it does**, measured on 3,000 real documents:

```
                vocabulary     tokens    avg doc length
whitespace only     64,988  1,116,323               372
cleaned             25,129    617,940               206
```

Stripping HTML matters most. 31% of documents contain tags, `<br />` alone 8,987
times. Removing punctuation *without* substituting a space fuses words across
the tag: `"great.<br />"` becomes the token `greatbr`, consuming the real word
`great` and making the document unmatchable for a "great" query.

---

## 9. `import faiss` before torch

**Problem.** Conda's `libomp.dylib` and the copy bundled inside the pip `torch`
wheel both try to initialize. Whichever loads second aborts the process:

```
OMP: Error #15: Initializing libomp.dylib, but found libomp.dylib already initialized.
```

**Decision.** `semantic.py` imports `faiss` at module level, before anything
that pulls in torch, and imports torch lazily inside functions. Tested:
`import faiss, torch` works, `import torch, faiss` aborts, and importing faiss
first also fixes the otherwise-failing `import duckdb; import torch`.

**Better fix, not yet taken.** Installing `pytorch` from conda-forge instead of
PyPI would make both link the same OpenMP runtime and remove the constraint
entirely. That means rebuilding the environment and re-verifying Metal support.

---

## 10. Documents are truncated by the embedder, and that is not fixed

**Problem.** `all-MiniLM-L6-v2` accepts 256 word-piece tokens and **silently
discards the rest**. No warning.

**Measured** on the current corpus:

| | avg chars | over the 256-token cap |
|---|---|---|
| Appliances | 1,927 | 39.9% |
| Video Games | 3,964 | 53.3% |
| Combined | 3,134 | 47.8% |

Nearly half the corpus is truncated, and Video Games roughly twice as severely as
Appliances. BM25 reads every word of both.

**Decision.** Accept and document it for Milestone 1, rather than hide it. It is
a genuine, measurable weakness of semantic search on this data and belongs in the
qualitative comparison. Whatever `build_document` emits first defines the vector,
which is why field order is a retrieval decision rather than formatting.

This is also why the product title is emitted **once**. It was previously
interpolated twice, which inflated its BM25 term frequency by 43% and consumed
roughly a quarter of the embedding window before any review text was reached.

---

## 11. Web search is gated in code, and kept in a separate provenance block

**Problem.** The corpus is a fixed 2023 snapshot. Asked "what is the current
price", RAG reports a stale figure *as though it were current*: a wrong answer
from a correctly functioning pipeline. And `price` is null for about half of all
products, so for those the corpus has nothing to report at all.

**Decision.** A Tavily web-search tool in `src/tools.py`, with two constraints.

**Gated deterministically, not by the model.** `should_search()` is a regex
check that fires on recency language, or on a price question when the retrieved
products have no price. Model-decided tool use would cost an extra round trip
against a free tier of roughly 80 calls per day, to decide something a regular
expression settles reliably. With one tool and two crisp conditions, the
deterministic gate is cheaper, testable offline, and never fires unexpectedly.

**Results go in a separate labelled block, never merged into the product
context.** This is the important half. The guarantee that makes the whole system
trustworthy is that any claim can be checked against the sources panel, and the
sources panel lists corpus products. A web price merged into the product blocks
would be unsupportable there, producing an answer where some claims are
checkable and others silently are not.

**Evidence it works.** On `what is the current price of a portable countertop
dishwasher`:

- *Without* the tool, the model reported corpus prices as "the current prices".
  Wrong.
- *With* it: "According to the context, the prices are $201.00, $189.99,
  $220.00. **From the web**, the typical price is said to be $799... **according
  to https://www.lowes.com/**... However, these web prices may differ from the
  listed prices in the context."

Two sources, two attributions, discrepancy surfaced rather than silently
resolved.

**Failures degrade rather than break.** `web_search()` catches every exception
and returns an explanatory string, so a missing key or an API change reduces the
answer to corpus-only instead of taking down the pipeline. A tool is an
enhancement, never a dependency.
