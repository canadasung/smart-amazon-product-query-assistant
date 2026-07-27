# Amazon Reviews 2023: measured facts

Everything here was measured against the real data or the live download server
during this project. Prefer these numbers over
re-deriving them.

Source: <https://amazon-reviews-2023.github.io/> (McAuley Lab, UCSD)
Mirror: <https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023>

## Category sizing

Download sizes are gzipped `Content-Length` from the server. Item and review
counts are from the dataset's own statistics table. "Reviews/item" is the metric
that matters most for this project, because `build_document` includes up to 20
reviews per product: a category averaging 4 reviews per item produces thin,
nearly useless documents.

| Category | Items | Reviews | Reviews/item | Download | Notes |
|---|---|---|---|---|---|
| Appliances | 94.3K | 2.1M | 22.3 | 321M | in use |
| Video_Games | 137.2K | 4.6M | 33.5 | 875M | in use, rich documents |
| Musical_Instruments | 213.6K | 3.0M | 14.0 | 586M | |
| Software | 89.2K | 4.9M | 54.9 | 534M | richest documents measured |
| Baby_Products | 217.7K | 6.0M | 27.6 | 965M | |
| Handmade_Products | 164.7K | 664K | 4.0 | 164M | too thin to be useful |
| Health_and_Personal_Care | 60.3K | 494K | 8.2 | 89M | small sibling of Health_and_Household |
| Office_Products | 710.4K | 12.8M | 18.0 | 2.0G | ~74 min to embed |
| Books | 4.4M | 29.5M | 6.7 | ~30G | do not attempt locally |

All 34 valid category names are listed in `utils.VALID_CATEGORIES`, each verified
to return HTTP 200. Names use underscores in place of spaces.

URL patterns:

```
{BASE}/review_categories/{Category}.jsonl.gz
{BASE}/meta_categories/meta_{Category}.jsonl.gz
BASE = https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw
```

## Schemas

**Reviews** (one row per review): `rating` (float), `title`, `text`, `images`,
`asin`, `parent_asin`, `user_id`, `timestamp` (epoch **milliseconds**),
`helpful_vote`, `verified_purchase` (bool).

**Metadata** (one row per product): `main_category`, `title`, `average_rating`,
`rating_number`, `features` (list), `description` (list), `price`, `images`,
`videos`, `store`, `categories` (list), `details` (dict), `parent_asin`,
`bought_together`.

Join key is `parent_asin`, which groups product variants. `asin` is the variant.

## Data traps, each measured

1. **`price` is null for 50.5% of Appliances products** (47,601 of 94,327).
   Formatting it unconditionally renders Python's float NaN as the literal
   string `nan`, putting `Price: nan` into half the corpus. BM25 then treats
   `nan` as an ordinary searchable word, and no amount of tokenizer cleaning
   removes it, because `nan` looks exactly like a real word. Fix at document
   construction, which is upstream of the tokenizer.

2. **`main_category` is not a usable category label.** Of products in the
   Appliances file, only 27.1% are labelled "Appliances"; 45.3% say "Tools &
   Home Improvement", 14.8% "Amazon Home", 5.0% null. The reliable label is the
   file the product came from, stored as `source_category`.

3. **`average_rating` is Amazon's site-wide figure, which differs from the mean
   of the reviews in this dump.** They differ by more than 0.1 for 62,960 of 94,319 Appliances
   products, sometimes by over two stars. Amazon counts star-only ratings and
   reviews not included here. A document can therefore show `Average Rating: 4.4`
   above reviews that average 2.88.

4. **Review text contains raw HTML.** 31% of Appliances documents contain tags,
   `<br />` alone 8,987 times per 3,000 documents. Deleting punctuation without
   substituting a space fuses words across the tag: `"great.<br />"` becomes the
   token `greatbr`, consuming the real word `great`.

5. **`read_json_auto` infers types from a sample** of roughly the first 20,480
   rows. If a column's type shifts later the scan fails mid-query. Use
   `sample_size=-1` or an explicit `columns={...}` if that happens.

## Performance, measured on an M-series Mac

| Operation | Scale | Time |
|---|---|---|
| DuckDB `count(*)` over 886 MB JSONL | 2.1M rows | 0.4 s, 380 MB peak RSS |
| DuckDB join reviews to meta | 2.1M x 94K | 0.9 s, 441 MB peak RSS |
| `build_document` | 94K products | 1.3 s |
| Tokenize + build BM25 | 94K docs | 7.5 s |
| MiniLM embedding, mps | 94K docs | ~10 min |
| MiniLM embedding, cpu | 94K docs | ~23 min (2.1x slower) |
| BM25 single query | 94K docs | 45-80 ms |

DuckDB streams: peak memory stays near 400 MB against 1.16 GB of input.
`pandas.read_json(lines=True)` on the same file would build every row as Python
objects first.

### The full corpus, end to end

The figures above are per-operation at the single-category scale. What a rebuild
of the current two-category corpus actually costs, on an M4 MacBook Air (24 GB,
fanless), with the raw `.gz` files already downloaded:

| Stage | Scale | Time |
|---|---|---|
| `download_data.py`, corpus stage only | 231,568 products | 35 s |
| `bm25.py` | 231,568 docs | 36 s |
| `semantic.py`, MiniLM on `mps` | 231,568 docs, 905 batches | **23 min 14 s** |
| Total | | **~25 min** |

Two things drive that number, and neither is document length.

**Document count.** Embedding scales with the number of documents, not their
size, because MiniLM truncates every document at 256 word-piece tokens. Only 37
percent of corpus text ever reaches the embedder. Video Games documents average
3,964 characters against Appliances' 1,927, and that costs nothing extra here,
although BM25 reads all of it.

**Sustained GPU load on a fanless machine.** Throughput fell from 3.18 batches/s
at the start to 1.54 s/batch by the end of the run, so the last batches cost
several times the first. A machine that can hold its clocks finishes closer to
the unthrottled rate.

For comparison, 94K documents on `mps` took about 10 minutes. 231,568 is 2.46x
that, which predicts roughly 25 minutes, and the measurement agrees.

## `all-MiniLM-L6-v2` truncation

`max_seq_length` is **256 word-piece tokens**, and truncation is silent.
Measured on 400 Appliances documents:

```
                    median   mean    p90    max
characters             750   1973   5245  21386
word-piece tokens      195    490   1283   5247

documents exceeding 256 tokens : 40%
share of all tokens embedded   : 37%
```

So 63% of corpus text never reaches the embedder, while BM25 indexes all of it.
Video Games documents average 3,964 characters against Appliances' 1,927, so the
effect is roughly twice as severe there. Whatever `build_document` places first
is what defines the vector.

## Environment gotchas

- **`import faiss` before torch.** Conda's `libomp.dylib` and torch's bundled
  copy conflict; whichever loads second aborts with `OMP: Error #15`. Importing
  faiss first loads conda's copy and torch reuses it. `import duckdb; import torch`
  alone also conflicts, and importing faiss anywhere earlier fixes that too.
- **LangChain's `FAISS.save_local` writes a pickle.** `index.pkl` holds the
  docstore, and `load_local` demands `allow_dangerous_deserialization=True`.
  Raw `faiss.write_index` is a native binary format with no such problem.
  `FAISS.load_local` is only "read two files, call the constructor", so the
  constructor can be called directly with an index rebuilt from Parquet.
