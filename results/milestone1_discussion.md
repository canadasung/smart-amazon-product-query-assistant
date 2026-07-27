# Milestone 1: retrieval comparison and discussion

Corpus: 231,568 products from 6,753,220 reviews, spanning Appliances and Video
Games. Query set: `data/queries.csv`, 10 queries across three difficulty tiers.

Full per-query results are in
[milestone1_retrieval_comparison.md](milestone1_retrieval_comparison.md),
regenerated with `python src/evaluate.py --mode retrieval`.

---

## Step 4.3: Comparing BM25 and semantic search

### The headline number

Top-5 overlap between BM25 and semantic search, per query:

| Query | Tier | Overlap |
|---|---|---|
| Q1 whirlpool dryer heating element replacement | easy | 0/5 |
| Q2 W10195416 dishwasher wheel | easy | 0/5 |
| Q3 nintendo switch tempered glass screen protector | easy | 0/5 |
| Q4 something to keep drinks cold in a dorm room | medium | 1/5 |
| Q5 something two people can play together on the couch | medium | 0/5 |
| Q6 game where you explore a huge open world | medium | 0/5 |
| Q7 quiet dishwasher for a small apartment under $400 | complex | 0/5 |
| Q8 co-op switch game for me and my 8 year old under 40 dollars | complex | 1/5 |
| Q9 why does my portable ice maker keep freezing up | complex | 0/5 |
| Q10 gift for someone moving into their first apartment | complex | 0/5 |

**Mean overlap: 0.2 out of 5.** The two retrievers return almost entirely
different products, on every tier, including the easy keyword queries where
agreement would be most expected.

This is the single most important measurement in Milestone 1. It means neither
method is a slightly better version of the other. They are answering different
questions, and it is the direct empirical case for hybrid retrieval.

### Where BM25 wins: Q2, exact identifiers

Query: `W10195416 dishwasher wheel`

| | Top result |
|---|---|
| BM25 | 4-Pack **W10195416** Lower Dishwasher Wheel, score 26.41 |
| Semantic | **W10195417** Upgraded Dishwasher Wheels, cosine 0.828 |

Semantic search returned **the wrong part**, differing by one digit, and ranked
it first with high confidence. Its second and third hits were a correct part and
an *upper* rack wheel.

BM25 wins because a part number appearing in a handful of documents has enormous
IDF. Embeddings shred such tokens into meaningless subword fragments, so
`W10195416` and `W10195417` land in nearly the same place. For any query
containing a model or part number, BM25 is the correct tool and no amount of
tuning fixes the embedding.

### Where semantic wins: Q4, describing a need without naming the product

Query: `something to keep drinks cold in a dorm room`

The query never says "fridge". Both retrievers found compact refrigerators, but
semantic additionally surfaced a **beverage can cooler** that BM25 missed
entirely, because it recognised "keep drinks cold" as the same concept expressed
differently.

### Where semantic fails: Q6, surface-form traps

Query: `game where you explore a huge open world`

| | Top results |
|---|---|
| BM25 | Just Cause 2, Arcania Gold Edition, Romancing Saga 3 |
| Semantic | **around the world in 80 days**, **Amazing Adventures: Around The World**, Northgard |

Semantic matched the literal phrase "around the world" rather than the
open-world *genre*. BM25 did better here. This is worth stating plainly because
it contradicts the intuitive assumption that semantic search always understands
intent better: it pattern-matches on surface form, and sometimes the surface
form is misleading.

Q10 shows the same failure more dramatically. Asked for a
`gift for someone moving into their first apartment`, semantic left the
Appliances category entirely and returned **Animal Crossing: Happy Home
Designer**, **The Sims 2: Apartment Pets**, and **Hello Kitty: Big City Dreams**:
games *about* apartments and home decorating. Its top score was 0.437, far below
the 0.7 to 0.8 it achieves on queries it handles well, so the model was in
effect signalling low confidence.

### Where both fail: Q7 and Q8, constraints

Query: `quiet dishwasher for a small apartment under $400`

Neither retriever enforced either constraint, for different reasons.

**BM25 destroyed the constraint during tokenization:**

```
'quiet dishwasher for a small apartment under $400'
   -> ['quiet', 'dishwasher', 'small', 'apartment', '400']
   dropped: ['for', 'a', 'under']
```

`under` is a stopword and `$` is not alphanumeric, so BM25 searched for the bare
number `400` with no notion of "less than". This is the complete explanation for
a result observed earlier in development, where the same query returned a
**ZLINE 400 CFM range hood**: a perfect match for the token `400`.

**Semantic dissolved it.** No dimension of a 384-vector means "price ceiling", so
"under $400" is smeared across the embedding alongside everything else.

The prices in BM25's top-5 all happened to fall under $400, but that is
coincidence: countertop dishwashers are simply cheap. Neither system addressed
"quiet" either, since noise level is discussed in review prose rather than titles.

Q8 (`co-op switch game ... under 40 dollars`) fails the same way, with three
constraints violated at once: a PS4 game, an Xbox game, and a $47.90 game all
appear in results for a Switch query with a $40 ceiling.

### Are the top results useful for the user's intent?

_(Your judgement. The data above supports: yes for easy queries, mixed for
medium, and no for complex ones where the intent contains a constraint.)_

### How performance varies by query type

| Tier | BM25 | Semantic | Notes |
|---|---|---|---|
| Easy (keyword) | strong | strong, except part numbers | Both usable; BM25 essential for identifiers |
| Medium (semantic) | surprisingly capable | usually better, but see Q6 | Semantic recognises paraphrase |
| Complex (constraints) | fails | fails | Neither can check a condition |

---

## Step 4.4: Summary of insights

### Strengths and weaknesses

**BM25**

- Strong: exact identifiers, model and part numbers, brand names. Reads the
  entire document, so review text is fully searchable.
- Weak: no synonym handling; numbers are just tokens; stopword removal can
  delete the operative word of a query, as `under` was.

**Semantic search**

- Strong: paraphrase and described needs, where query and document share no
  vocabulary.
- Weak: exact identifiers; misled by surface form (Q6, Q10); and it reads only
  the first **256 word-piece tokens** of a document. Measured on this corpus,
  **47.8% of documents exceed that limit** (39.9% of Appliances, 53.3% of Video
  Games), so for roughly half the corpus semantic search never sees past the
  title, metadata, and first review or two. BM25 reads every word of both.

### Query types that are hard for both

Any query containing a **constraint to be checked** rather than a topic to be
matched: a price ceiling, a platform requirement, an age suitability judgement,
or an attribute buried in review prose such as "quiet". Retrieval scores
similarity; it has no operation for "reject if greater than" and no way to say
"none of these qualify".

Q9 (`why does my portable ice maker keep freezing up`) is a further case: it is
a question, not a product request. Retrieval can only return products, which is
the best it can possibly do, while the answer lives inside review text.

### Where RAG or reranking would help

The 0.2/5 overlap means each retriever finds relevant products the other misses,
so **fusion should raise recall before generation even begins**. `src/hybrid.py`
implements Reciprocal Rank Fusion for this reason.

Beyond that, the constraint failures are not retrieval problems at all and
cannot be fixed by better ranking. They need a component that can read
`$47.90`, compare it to `$40`, and exclude the product with a stated reason.
That is Milestone 2.

### Practical notes

| | BM25 | Semantic |
|---|---|---|
| Build, 231,568 docs | ~35 s | ~40 min |
| Load | 33 s (rebuilt from 19M tokens) | 1 s (binary read) |
| Query | 45 to 890 ms | ~5 ms plus encoding |
| Index size | 200 MB (tokenized corpus) | 339 MB (FAISS) |

The load asymmetry is worth noting for the app: FAISS reads a binary array,
while BM25 reconstructs its statistics from Python strings on every start.

_(Add any further observations of your own here.)_
