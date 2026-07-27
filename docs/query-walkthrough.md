# One query, four modes: a complete trace

A worked example. This document follows a single query end to end through BM25,
semantic search, hybrid fusion, and RAG, printing what each stage actually
produces. Every value below came from running the real system on the real
corpus of 231,568 products.

Start here if you want to see what happens before reading why it happens.
[retrieval-concepts.md](retrieval-concepts.md) explains the retrieval algorithms;
[rag-concepts.md](rag-concepts.md) explains the RAG architecture.

**The query, chosen because it defeats three of the four modes:**

```
quiet dishwasher for a small apartment under $400
```

It carries two constraints that retrieval cannot enforce: a price ceiling, and
an attribute ("quiet") that lives in review prose rather than product titles.

---

## Mode 1: BM25

```
1. TOKENIZE the query
     'quiet dishwasher for a small apartment under $400'
   -> ['quiet', 'dishwasher', 'small', 'apartment', '400']
   dropped: ['for', 'a', 'under']

2. SCORE all 231,568 documents      887 ms, scores from 0.00 to 22.73
3. SORT, take top 5, map row positions -> parent_asin
4. App filters by category and price, renders result cards
```

Top 5:

| # | score | price | product |
|---|---|---|---|
| 1 | 22.73 | $310 | SoloRock 6 Settings Countertop Dishwasher |
| 2 | 20.92 | $320 | Countertop Dishwasher, Portable Dishwasher |
| 3 | 20.78 | $293 | SPT SD-2225DW Compact Countertop Dishwasher |
| 4 | 20.61 | no price | Danby DDW1809W 18" Built-In Dishwasher |
| 5 | 19.67 | $300 | PETSITE Countertop Dishwasher |

### The most important line in this document

Look at step 1. `$400` became the bare token **`400`**, and the word **`under`
was deleted as a stopword**.

BM25 never searched for "under $400". It searched for the *number* 400, with no
concept of "less than". The constraint dissolved during tokenization, before
scoring even began.

This is the complete explanation for a result that looked bizarre in Milestone 1:
the same query once returned a **ZLINE 400 CFM range hood** in third place. That
listing is a perfect match for the token `400`. BM25 was not malfunctioning. It
was doing exactly what it does, on a query whose meaning did not survive
preprocessing.

The prices above being under $400 is **coincidence**, not filtering. Countertop
dishwashers are simply cheap.

---

## Mode 2: Semantic

```
1. ENCODE the query into a vector          198 ms
     shape (1, 384), L2 norm 1.0000
     first dims: [0.004, -0.019, 0.079, 0.018, -0.009, -0.038]
   NO tokenization. NO stopword removal. The whole sentence is embedded.

2. FAISS inner product against all 231,568 vectors      36 ms
3. Top 5 by cosine similarity
```

| # | cosine | price | product |
|---|---|---|---|
| 1 | 0.696 | $300 | COSTWAY Countertop Dishwasher, Compact Built-in |
| 2 | 0.672 | no price | Sunbeam DWSB3602GWW Compact Countertop Dishwasher |
| 3 | 0.666 | no price | GE PDT750SMFES Profile 24" Slate |
| 4 | 0.657 | $370 | COSTWAY Countertop Dishwasher, 6 Place Setting |
| 5 | 0.646 | $290 | COSTWAY Portable Countertop Dishwasher |

A completely different mechanism. Nothing is dropped, because there are no
tokens to drop: the whole sentence becomes one point in 384-dimensional space.

But the constraint is lost anyway, differently. There is no dimension meaning
"price ceiling", so "under $400" is smeared across 384 floats alongside
everything else in the sentence. **BM25 deletes the constraint; semantic search
dissolves it.** Neither enforces it.

Note also how little the two result sets share.

---

## Mode 3: Hybrid

```
1. Run BOTH retrievers, 200 candidates each
     bm25: 200, semantic: 200, overlap: only 51 products
2. DISCARD the scores, keep only ranks, fuse with 1/(60 + rank)
     fused pool: 349 unique products
3. Top 5 by fused score
```

| # | fused | bm25 rank | semantic rank | price | product |
|---|---|---|---|---|---|
| 1 | 0.02947 | 11 | **5** | $290 | COSTWAY Portable Countertop Dishwasher |
| 2 | 0.02750 | **1** | 30 | $310 | SoloRock 6 Settings Countertop Dishwasher |
| 3 | 0.02642 | 7 | 27 | $370 | Whynter CDW-6831WES 6 Place Setting |
| 4 | 0.02533 | 17 | 21 | no price | Sunbeam DWSB3607WW Portable |
| 5 | 0.02459 | 25 | 18 | no price | ROVSUN Portable Countertop Dishwasher |

The rank columns are the interesting part.

**BM25's number one hit lands at number two.** SoloRock was rank 1 for BM25 but
rank 30 for semantic, so its total falls behind COSTWAY, which neither retriever
ranked first but both ranked respectably (11 and 5).

That is RRF's flat curve working as designed: with `k = 60`, rank 1 scores 1/61
and rank 5 scores 1/65, only 6% apart. **Agreement across retrievers outweighs
confidence from one.**

Notice also that the raw scores are gone. 22.73 and 0.696 were never reconciled,
because only ranks 11 and 5 entered the arithmetic. That is the whole point of
rank-based fusion.

---

## Mode 4: RAG

```
steps 1-3   IDENTICAL to hybrid. The same 5 products.
4. FETCH doc_text for those 5 from DuckDB     26,712 chars (~6,678 tokens)
5. TRIM into a context block                   2,924 chars (~731 tokens), 90% smaller
6. Wrap in the 'grounded' system prompt, send to the LLM        0.79 s
7. Display the answer ABOVE its sources
```

**RAG does not replace retrieval, it wraps it.** Steps 1 to 3 are byte-identical
to hybrid mode. RAG is those three steps plus four more.

Step 5 is where the reviews arrive in a usable form:

```
Product: COSTWAY Portable Countertop Dishwasher, Compact Dishwasher with 5 L B...
ASIN: B095PCMFBW | Category: Appliances | $289.99 | 4.0/5 stars
Customer reviews:
  - (39 votes) Stinking cute!: This little boy is powerful and so drinking cut...
  - (28 votes) It gets the job done!: Nice addition to my small apartment. I'm...
```

Two things changed that matter:

- **Price is now the explicit string `$289.99`**, a value to be read, not a token
  to be matched.
- **Reviews are labelled as reviews**, so the model knows they are opinions about
  the product rather than part of its name.

The generated answer:

> Based on the customer reviews, I recommend the following products:
>
> 1. COSTWAY Portable Countertop Dishwasher. One reviewer mentioned it is "very quiet".
> 2. Whynter CDW-6831WES. A reviewer stated it is "indeed very quiet" with a noise rating under 45 dBA.
> 3. SoloRock 6 Settings Countertop Dishwasher. Although there are no specific reviews mentioning quietness, its price is under $400.
>
> **I excluded the Sunbeam DWSB3607WW and the ROVSUN Portable Countertop Dishwasher because their prices are not listed.**

That final sentence is **impossible in modes 1 through 3**. It requires reading a
field, noticing the value is absent, deciding that absence disqualifies the
product, and saying so. Ranking cannot express any of that.

It is also the answer to "quiet", which came from review text that no title
contains.

---

## Side by side

| | BM25 | Semantic | Hybrid | RAG |
|---|---|---|---|---|
| Query becomes | 5 tokens | 384 floats | both | both, then prose |
| Sees all 231,568? | yes | yes | yes | **no, only 5** |
| Time | ~890 ms | ~230 ms | ~1.1 s | ~1.9 s |
| Handles "under $400" | no, `under` deleted | no, dissolved | no | **yes** |
| Handles "quiet" | only as a keyword | only as a direction in space | both, weakly | **yes, from reviews** |
| Can say "none qualify" | no | no | no | **yes** |
| Output | ranked list | ranked list | ranked list | **prose plus sources** |

The first three all end at "here are 5 products, ranked." Only the fourth
answers the question that was asked.

---

## What the trace teaches

**1. Preprocessing can destroy meaning before any algorithm runs.** The single
most consequential moment for BM25 was tokenization, not scoring. `under` became
nothing and `$400` became `400`. If a query behaves strangely, inspect the
tokens before suspecting the ranking.

**2. The two retrievers fail differently, which is why fusion helps.** Their
candidate pools overlapped on only 51 of 200 products. If they agreed, the second
retriever would be redundant.

**3. Fusion trades peak accuracy for reliability.** BM25's best hit was demoted
because semantic disliked it. That is the mechanism protecting you from either
retriever's individual mistakes, and it is also how a good single-retriever hit
can get buried.

**4. RAG's advantage is reasoning, not data.** It saw **less** text than BM25
indexed: 731 tokens against 6,678 in the raw documents, a 90% reduction. What
changed was the operation, from ranking to reading.

**5. Retrieval sets a hard ceiling.** The LLM only ever saw 5 products out of
231,568. If the right one had ranked 6th, no prompt could have recovered it.
When a RAG answer is wrong, check the sources panel first: most of the time the
model behaved correctly on bad input.

---

## Reproducing this

```bash
# modes 1 to 3, retrieval only
python src/bm25.py     --query "quiet dishwasher for a small apartment under 400 dollars"
python src/semantic.py --query "quiet dishwasher for a small apartment under 400 dollars"
python src/hybrid.py   --query "quiet dishwasher for a small apartment under 400 dollars"

# mode 4, full RAG with sources
python src/rag_pipeline.py --query "quiet dishwasher for a small apartment under \$400"

# swap any component
python src/rag_pipeline.py --query "..." --retriever semantic --prompt concise
python src/rag_pipeline.py --query "..." --model ollama:llama3.1:8b
```

To see the tokenization step yourself, which is where the constraint was lost:

```python
from utils import tokenize
tokenize("quiet dishwasher for a small apartment under $400")
# ['quiet', 'dishwasher', 'small', 'apartment', '400']
```
