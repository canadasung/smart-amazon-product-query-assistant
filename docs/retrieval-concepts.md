# How BM25 and semantic search actually work

A learning document, written for this project. Every example uses the real
Appliances and Video Games corpus, and every number in it was measured rather
than assumed.

The two retrievers in `src/` answer the same question, "which products match
this query", using completely different theories of what "match" means. Neither
is better. They fail in different ways, which is the whole reason to build both.

---

## Part 1: The problem both are solving

You have 231,568 product documents. A user types a sentence. You must return the
5 best products, in order, in well under a second.

Two families of answer exist:

- **Lexical retrieval** (BM25): score by *word overlap*. A document matching the
  query's words is relevant.
- **Dense retrieval** (semantic search): score by *meaning*. Turn text into a
  vector such that similar meanings land near each other, then find the nearest
  vectors.

Everything below builds up each idea from the pieces it is made of.

---

## Part 2: BM25

### 2.1 Start with counting

The naive idea: score a document by how many query words it contains.

Query `portable ice maker`, and a document mentioning "ice" 8 times looks better
than one mentioning it once. That instinct is **term frequency (TF)**.

It breaks immediately, in two ways, and BM25 is essentially the fix for both.

### 2.2 Problem one: common words are worthless

Every document in an appliance corpus contains "the". Matching it tells you
nothing. Matching "nugget" tells you a great deal.

The fix is **inverse document frequency (IDF)**: weight a term by how *rare* it
is across the corpus.

$$\text{IDF}(t) = \ln\left(\frac{N - n_t + 0.5}{n_t + 0.5} + 1\right)$$

where `N` is the total number of documents and `n_t` is how many contain term
`t`. Rare term, small `n_t`, large IDF.

This is why the `Price: nan` bug mattered so much. When half the corpus contains
the literal token `nan`, `n_t` is about 47,000 out of 94,000, and the term has
nearly zero IDF: harmless in itself, but it inflated every document's length,
which matters for the next fix.

### 2.3 Problem two: repeated terms give diminishing returns

A document mentioning "ice" 40 times is not 40 times more about ice than one
mentioning it once. The tenth mention adds far less than the second.

BM25 applies **saturation** through the `k1` parameter:

$$\frac{f(t, d) \cdot (k_1 + 1)}{f(t, d) + k_1}$$

As `f` grows, this curve flattens toward `k1 + 1`. With `k1 = 1.5` (our default):

| occurrences | contribution | gain per additional occurrence |
|---|---|---|
| 1 | 1.000 | |
| 2 | 1.429 | +0.429 |
| 5 | 1.923 | +0.165 |
| 20 | 2.326 | +0.027 |
| 100 | 2.463 | +0.002 |

Diminishing returns, deliberately. `k1 = 0` would ignore counts entirely;
large `k1` approaches raw counting.

**This is exactly why the duplicated title mattered.** Emitting the title twice
doubled every title term's `f`, moving each from 1.00 to 1.43, a 43% boost. Not
catastrophic, and arguably a legitimate field-weighting trick, but it was
happening by accident.

### 2.4 Problem three: long documents cheat

A 10,000-word document contains more of everything. Without correction, verbose
documents dominate every query.

**Length normalization**, via `b`, divides by document length relative to the
corpus average:

$$k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)$$

`b = 0` disables it; `b = 1` fully normalizes; `b = 0.75` (our default) is the
usual compromise. A document twice the average length gets penalized, but not
by the full factor of two.

This is why tokenization changes the arithmetic. Cleaning cut our average
document from 372 tokens to 206. Since scores depend on `|d| / avgdl`, changing
the tokenizer changes every score in the corpus.

### 2.5 Putting it together

$$\text{BM25}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{f(t,d)\cdot(k_1+1)}{f(t,d) + k_1\cdot\left(1 - b + b\cdot\frac{|d|}{\text{avgdl}}\right)}$$

Intimidating in symbols, simple in words: **for each query term, how rare is it,
how often does it appear here, and is this document suspiciously long?** Sum
over the query terms.

Scores are unbounded and corpus-relative. Our ice-maker query scored around 23.
There is no "good" BM25 score in the abstract; only ranks within one query mean
anything. **This matters for hybrid search**: you cannot average a BM25 score of
23 with a cosine similarity of 0.79. They must be normalized to a shared scale
first.

### 2.6 Why the tokenizer is part of the algorithm

BM25 never sees text. It sees token lists. So `tokenize()` in `utils.py` defines
the entire vocabulary the engine can reason about, for documents *and* queries.

If a document is tokenized to `["stainless", "steel"]` and the query to
`["Stainless", "Steel"]`, they share nothing. Case, punctuation, and HTML all
have to be handled identically on both sides. That is why the function lives in
`utils.py` and is imported by both the indexer and the searcher, instead of
being written twice.

Our tokenizer strips HTML, lowercases, keeps alphanumeric runs, drops stopwords
and single characters. Effect on 3,000 real documents:

```
                vocabulary     tokens    avg doc length
whitespace only     64,988  1,116,323               372
cleaned             25,129    617,940               206
```

### 2.7 What BM25 is good at, and where it fails

Strong at exact identifiers: model numbers, brand names, part codes. A query for
`W10195416` finds that dishwasher wheel and nothing else, because IDF is enormous
for a term appearing in one document. No embedding model reliably does this.

It fails whenever meaning is not in the words. Two measured examples from our
corpus:

**Vocabulary mismatch.** Query `stainless steel refrigerator water filter`
returned *braided steel water supply lines* instead of filters. Every query word is
present in those documents. BM25 has no concept that "filter" is the head noun
and "stainless steel" is a modifier.

**Numbers are just tokens.** Query `quiet dishwasher for a small apartment under
$400` returned a **ZLINE range hood** in third place, because its title contains
"400 CFM". BM25 matched the digits in your price ceiling against an airflow
rating. It cannot know that `$400` is a constraint.

---

## Part 3: Semantic search

### 3.1 The core idea

Instead of counting words, convert text into a point in space, positioned so
that *meaning* determines location. "Portable ice maker" and "countertop nugget
ice machine" share almost no words but should land close together.

That point is an **embedding**: a fixed-length list of numbers. Ours are 384
numbers per document, from `all-MiniLM-L6-v2`. Those 384 dimensions are learned,
not designed. No single one means "coldness". Meaning is distributed across all
of them.

### 3.2 How the model learns positions

MiniLM is a small transformer trained on hundreds of millions of sentence pairs
known to be related (a question and its answer, a title and its body). Training
pushes related pairs together and unrelated pairs apart. After enough examples,
the geometry encodes semantic similarity.

Crucially it produces one vector per *token*, then **pools** them (averaging,
here) into one vector for the whole text. That averaging is a real limitation: a
2,000-word document is compressed into the same 384 numbers as a 5-word query,
and detail is unavoidably lost.

### 3.3 Measuring closeness

**Cosine similarity**: the cosine of the angle between two vectors, ignoring
their lengths.

$$\cos(\theta) = \frac{A \cdot B}{\|A\| \|B\|}$$

Range is -1 to 1. Ignoring magnitude is what we want, since a long document
should not score higher merely for being long. Contrast BM25, which needed an
explicit `b` parameter to achieve the same thing.

**The normalization trick used in `semantic.py`.** If every vector is scaled to
length 1, the denominator becomes 1, and cosine similarity reduces to a plain
dot product. So we normalize at encode time (`normalize_embeddings=True`) and
then use `IndexFlatIP`, FAISS's inner-product index. The inner product *is* the
cosine similarity. Same answer, one less operation per comparison, across
231,568 documents per query.

### 3.4 What FAISS contributes

FAISS stores vectors and finds nearest neighbours fast. `IndexFlatIP` is the
simplest kind: "Flat" means it stores every vector uncompressed and compares
against all of them. Exact, no approximation.

Brute force sounds slow but is not, at our scale: 231,568 x 384 multiply-adds is
about 89 million operations, which SIMD hardware does in milliseconds.

FAISS also offers approximate indexes (`IndexIVFFlat`, `IndexHNSW`) that trade
exactness for speed.

An earlier version of this document claimed those were "worth it in the
millions-of-vectors range" and that we were far below it. Measuring it showed
the speed half of that claim was wrong. Benchmarked on our own 231,568 vectors,
with the exact index as ground truth and 500 product titles as queries:

| Index | Recall@10 | Query ms | Size MB |
|---|---|---|---|
| `IndexFlatIP`, exact, current | 1.000 | 5.49 | 356 |
| HNSW M=16, efSearch=64 | 0.936 | 0.11 | 389 |
| HNSW M=32, efSearch=128 | 0.985 | 0.32 | 419 |
| IVFFlat nlist=481, nprobe=8 | 0.906 | 0.12 | 358 |
| IVFFlat nlist=481, nprobe=64 | 0.990 | 0.79 | 358 |

**HNSW is 17x faster at 98.5% recall, at our scale.** Approximation is already
paying off here, well below a million vectors.

We kept exact search anyway, for a different reason than the original one.
Encoding the query with MiniLM costs **5.51 ms**, almost exactly what the exact
search costs, so:

| | Encode | Search | Total |
|---|---|---|---|
| Exact | 5.51 | 5.49 | **11.0 ms** |
| HNSW M=32, efSearch=128 | 5.51 | 0.32 | **5.8 ms** |

The 17x becomes **1.9x end to end**, because the encoder becomes the bottleneck
as soon as search stops being one. Giving up 1.5 percent of recall to save 5 ms
that no user perceives is a bad trade.

**Where it flips.** Exact search is O(N). At 5.49 ms for 231,568 vectors, 10
million extrapolates to roughly 237 ms per query, which is visible and 40x the
encoding cost. HNSW is O(log N) and stays under a millisecond. The crossover is
somewhere around 1 to 2 million vectors, where exact search stops hiding behind
the encoder.

Two details from the same run. IVF costs almost nothing in memory (358 MB
against 356) because it stores only centroids, while HNSW's graph adds 18
percent. And building either is cheap next to embedding: 6 s for IVF, 35 s for
HNSW, against 23 minutes to produce the vectors in the first place.

### 3.5 The truncation limit, which is severe here

`all-MiniLM-L6-v2` accepts **256 word-piece tokens** and silently discards the
rest. No warning, no error.

Measured on 400 Appliances documents:

```
                    median   mean    p90    max
characters             750   1973   5245  21386
word-piece tokens      195    490   1283   5247

documents over the 256 cap : 40%
share of all tokens embedded : 37%
```

**63% of our corpus text never reaches the embedder**, while BM25 indexes every
word of it. Whatever `build_document` places first determines the vector, so
field order is a retrieval decision as much as a formatting one. Video Games documents
average 3,964 characters against Appliances' 1,927, so the loss is roughly twice
as severe there.

### 3.6 Where semantic search fails

**Exact identifiers.** A part number like `W10195416` was never meaningfully
represented in training. It gets split into subword fragments and lands nowhere
useful. BM25 nails this; embeddings do not.

**Surface-form traps.** Query `appliance that is quiet enough for a studio
apartment` returned an **LG Studio** refrigerator, because the brand name
"Studio" is lexically identical to the "studio" in "studio apartment". A
reminder that these models pattern-match.

**Constraints.** "Under $400" and "quiet" are conditions to be *checked*, not
topics to be *matched*. Embeddings have no mechanism for filtering. Neither does
BM25. This is the gap an LLM fills in Milestone 2.

---

## Part 4: Side by side

| | BM25 | Semantic |
|---|---|---|
| Matches | words | meaning |
| Unit | token counts | 384-d vectors |
| Score | unbounded, corpus-relative | -1 to 1, cosine |
| Handles synonyms | no | yes |
| Handles part numbers | excellent | poor |
| Reads whole document | yes | first 256 tokens only |
| Needs training data | no | yes (pretrained) |
| Build cost, 231K docs | ~30 s | ~25 min |
| Load cost | 8.3 s (rebuild from tokens) | 1.0 s (read binary) |
| Query cost | 45-80 ms | ~5 ms plus encoding |
| Tunable knobs | `k1`, `b`, tokenizer | model choice, pooling |

The load-time asymmetry is worth understanding: FAISS reads a binary array, while
BM25 reconstructs its statistics from 19 million Python strings.

---

## Part 5: Why hybrid comes next

On five test queries against the Appliances corpus, **top-3 overlap was 0 of 3
on four of them**. The two systems were finding almost entirely different
products for the same query.

That is the argument for hybrid retrieval in one number. If they agreed, the
second system would be redundant. They disagree because they are wrong about
different things, so combining them covers more ground than either alone.

### 5.1 The obstacle: the two score scales are incompatible

You cannot simply add the scores together.

```
BM25    unbounded, corpus-relative     roughly 13 to 37 on our corpus
cosine  bounded to [-1, 1]             roughly 0.4 to 0.85 on our corpus
```

Averaging 23.9 and 0.704 is meaningless. Worse, a naive sum lets BM25 decide
every ranking outright, because `30.0 + 0.1` beats `29.0 + 0.9`. The semantic
retriever would contribute nothing at all while appearing to participate.

**Every hybrid method is fundamentally an answer to this one problem.** There
are two standard answers, and `src/hybrid.py` implements both.

### 5.2 Reciprocal Rank Fusion: throw the scores away

If scores are the problem, stop using them. Ranks are directly comparable
between systems: rank 1 means the same thing to both.

$$\text{RRF}(d) = \sum_{\text{retrievers}} \frac{1}{k + \text{rank}(d)}$$

Each retriever contributes `1 / (k + rank)` for every document it ranks. A
document found by both accumulates two contributions.

**Why k = 60, and why it is the most important part.** Without `k`, rank 1
scores 1.0 and rank 2 scores 0.5, a cliff so steep that one retriever's top hit
dominates everything. With `k = 60`:

```
rank 1  ->  1/61 = 0.01639
rank 2  ->  1/62 = 0.01613     only 1.6% lower
rank 10 ->  1/70 = 0.01429
```

The curve is nearly flat. Being ranked *decently by both* now beats being ranked
*first by one*. That single constant is what makes RRF reward **consensus over
confidence**, and it is the property that determines everything RRF does well
and badly. The value comes from Cormack et al. (2009).

### 5.3 Weighted score fusion: normalize, then blend

Keep the scores, but put them on a common scale first. Min-max each retriever's
scores into [0, 1] over the candidate pool, then weight:

$$\text{score} = \alpha \cdot \text{BM25}_{\text{norm}} + (1-\alpha)\cdot\text{cosine}_{\text{norm}}$$

`alpha = 1` is pure BM25, `alpha = 0` is pure semantic, `alpha = 0.5` gives each
equal influence.

This keeps magnitude information that RRF discards, so a document that a
retriever is *overwhelmingly* confident about stays visible. The costs are that
one outlying score compresses everything below it, and that normalizing over the
candidate pool instead of the whole corpus means fused scores are not
comparable across queries. They rank correctly; they do not mean anything on
their own.

### 5.4 Measured on our corpus: three wins and one real cost

**Hybrid fixed an error I expected it to amplify.** On `W10195416 dishwasher
wheel`, semantic's top hit was **W10195417**, the wrong part, off by one digit:

```
SEMANTIC    W10195417 Upgraded Wheels        <- wrong part, ranked 1st
HYBRID rrf  W10195416 Wheel Assembly         all three correct
            Darmito W10195416
            Ansoon W10195416
```

W10195417 was semantic rank 1 but nowhere near BM25's top, so consensus filtered
it out. This is exactly what the flat RRF curve is for.

**Hybrid combined two disjoint but equally correct answer sets.** On `something
two people can play together on the couch`, BM25 found Trine and Knack 2 while
semantic found Overcooked! and Brawlout. All four are genuinely couch co-op
games. Hybrid returned Overcooked!, Trine, and Knack 2, a better list than
either produced alone.

**And the cost.** On `game where you explore a huge open world`, BM25's top hit
was Just Cause 2, a real open-world game. Hybrid **dropped it**, because semantic
ranked it poorly. It surfaced Outer Wilds instead (semantic rank 7, BM25 rank
33), which is arguably a better answer, but the mechanism is the point: a
document only one retriever recognised was discarded for lack of agreement.

### 5.5 So is hybrid better?

**Usually, but not always, and the failure mode is predictable.**

Hybrid **raises the floor**: requiring agreement protects you from either
retriever's individual mistakes, which is why the wrong part number vanished.

Hybrid **can lower the ceiling**: when one retriever is decisively right and the
other decisively wrong, averaging dilutes the correct answer. On a pure part
number query, plain BM25 is the better tool, and no fusion parameter changes
that.

The practical reading: hybrid is the best *default* when you do not know what
kind of query is coming, which is exactly the situation a search box is in. It
is still beaten by a single retriever on some individual queries.

### 5.6 What fusion cannot do

Neither method invents recall. A document that appears in **neither** candidate
list cannot be returned, no matter how the scores are combined. That is why
`HybridSearch` fetches 200 candidates from each retriever instead of 5: fusion
can only reorder what retrieval already found.

Fusion also needs a stable document identity to merge on. That is why both our
retrievers return `parent_asin` instead of row positions, and why duplicate ids
across categories had to be resolved during the corpus build. Merging on
positions would silently combine unrelated products.

And fusion still cannot check a constraint. "Under $400" and "quiet" remain
unhandled by BM25, by semantic, and by any combination of the two. That gap is
what the LLM closes in Milestone 2.

---

## Glossary

- **Corpus**: the full searchable collection. Ours is 231,568 product documents.
- **Document**: one searchable unit. Ours is one product, built by
  `build_document`.
- **Term / token**: one indexed word, after `tokenize`.
- **TF**: how often a term occurs in one document.
- **IDF**: how rare a term is across the corpus.
- **Embedding**: a fixed-length numeric vector representing text.
- **Cosine similarity**: angle-based closeness, -1 to 1.
- **Dense vs sparse**: embeddings are dense (all 384 slots used); BM25 is sparse
  (a document touches a few thousand of ~25,000 vocabulary slots).
- **ANN**: approximate nearest neighbour, trading exactness for speed. We use
  exact search. Benchmarked against HNSW and IVF in section 3.4: approximation
  is faster even here, but the saving disappears behind the query encoder.
- **Recall@k**: of the k results exact search would return, the share an
  approximate index also finds. The number that prices an ANN tradeoff.
- **Pooling**: collapsing per-token vectors into one per-document vector.
- **Fusion**: combining several ranked lists into one.
- **RRF**: Reciprocal Rank Fusion, which fuses by rank.
- **Candidate pool**: the documents fetched from each retriever before
  fusion. Fusion reorders these and cannot add to them.

## Further reading

- Robertson and Zaragoza, *The Probabilistic Relevance Framework: BM25 and
  Beyond* (2009), the definitive BM25 treatment.
- Reimers and Gurevych, *Sentence-BERT* (2019), the method behind
  sentence-transformers.
- Johnson, Douze, Jegou, *Billion-scale similarity search with GPUs* (2017), the
  FAISS paper.
- The `rank_bm25` source is around 100 readable lines and maps directly onto the
  formula in Part 2.5.
- Cormack, Clarke, Buettcher, *Reciprocal Rank Fusion Outperforms Condorcet and
  Individual Rank Learning Methods* (2009), the source of RRF and of k = 60.
- `src/hybrid.py` implements both fusion methods in about 100 lines, and
  `tests/test_hybrid.py` pins the properties described in Part 5.
