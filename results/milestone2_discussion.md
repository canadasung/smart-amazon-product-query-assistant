# Milestone 2: RAG pipeline discussion

Corpus: 231,568 products from 6,753,220 reviews. Pipeline:
`src/rag_pipeline.py`, prompts in `src/prompts.py`, models via `src/llm.py`.

Per-query answers with their sources are in
[milestone2_rag_evaluation.md](milestone2_rag_evaluation.md), regenerated with
`python src/evaluate.py --mode rag`.

---

## Step 1.2: Model choice and rationale

**Primary generator: `llama-3.3-70b-versatile`, served by Groq.**
**Comparison model (Final Milestone): `openai/gpt-oss-20b`, also Groq.**
**Local fallback: `llama3.1:8b` via Ollama.**

### Why hosted rather than local

The development machine is an M4 MacBook Air with 24 GB of unified memory. The
retrieval stack alone occupies **5.13 GB** once loaded (BM25 4.1 GB, FAISS
0.8 GB, MiniLM 0.25 GB), leaving roughly 11 to 13 GB after macOS, a browser, and
an editor. The machine is also fanless, and thermal throttling was observed
during the 40-minute embedding run, where throughput fell from 1.1 s/batch to
2.5 s/batch.

Hosting the model leaves all local memory to the retrieval stack and removes the
thermal ceiling from a workload that involves many sequential generations.

### Why Groq rather than the HuggingFace Inference API

- **Speed, which compounds.** Groq's LPU hardware delivers 280 tok/s for the 70B
  model. Prompt-variant experiments and a two-model comparison involve dozens of
  calls, so latency differences multiply.
- **A stable, published model list.** HuggingFace's set of warm, free-tier
  models shifts and cold-starts; reproducibility requires that a model id still
  work months later.
- **One key, one client class, two models.** The Final Milestone comparison
  becomes a loop over a model name with everything else held constant. Comparing
  two models served by different backends with different quantization would not
  be a controlled comparison.

Both routes serve open-source models, so the assignment's "open source model"
requirement is met either way.

### Why a 70B model

Measured on identical RAG context, `llama3.1:8b` produced correct-looking
recommendations with **fabricated justifications**: it claimed a **$370**
dishwasher was "above the $400 budget", and that a **$19.99** game was "above
your budget" when the real disqualifier was its Xbox platform. Both statements
contradicted the context in its own prompt.

`llama-3.3-70b-versatile` made no such errors on the same inputs. In RAG the
failure mode is rarely poor prose, it is confident wrong facts, and that is what
model scale improved here.

The local model was **22 to 37 times slower** (11 to 26 s versus 0.5 to 0.8 s),
so there was no accuracy-versus-speed trade to make. It is retained for
iterating without consuming API quota.

### The constraint that shaped the design

Groq's free tier permits 30 requests/minute and 100,000 tokens/day. Measured
against full top-5 documents (4,000 to 6,000 tokens), that allowed roughly **22
RAG calls per day**, which is not enough for prompt experiments. This drove the
context-trimming decision in Step 2.2.

---

## Step 2.3: Prompt variant findings

Three variants in `src/prompts.py`, deliberately different in kind rather than
wording:

| Variant | Approach |
|---|---|
| `baseline` | Minimal steering, close to the assignment's example. A control. |
| `grounded` | Explicit anti-hallucination rules; exclusions must state the constraint failed. **Default.** |
| `concise` | Constrains output *shape* (RECOMMENDED / NOT RECOMMENDED) rather than reasoning. |

Compared on `co-op switch game for me and my 8 year old under 40 dollars`, with
the same model and the same retrieved products:

| Variant | Length | Behaviour |
|---|---|---|
| `baseline` | 476 chars | Recommended TowerFall, then also suggested a $40 game while noting it was over budget. Volunteered no exclusions. |
| `grounded` | 836 chars | Recommended two, and explained every exclusion with its specific failure: "for PS4, not Switch", "$47.90, above your budget". |
| `concise` | 757 chars | Split into RECOMMENDED / NOT RECOMMENDED. Recommended only TowerFall and explicitly rejected all four others. |

### The finding worth reporting

**`concise` handled the budget constraint most strictly**, rejecting the $39.99
game as not "under 40 dollars", while `baseline` and `grounded` both recommended
it with a caveat.

Format pressure produced stricter constraint handling than the explicit
grounding rules did. Forcing a NOT RECOMMENDED section appears to make the model
adjudicate every candidate rather than mention only the easy ones. This was not
the predicted outcome, and it is a good argument for comparing prompt variants
empirically rather than reasoning about them.

`grounded` remains the default because its rules target the measured failure
mode directly. In particular, rule 4 ("if a price is not listed, say so rather
than guessing") produced this on Q7:

> I excluded the Sunbeam and the ROVSUN **because their prices are not listed**.

That is precisely the sentence `llama3.1:8b` could not produce; it guessed
instead.

---

## Step 5: Qualitative evaluation

Ratings are to be filled in from
[milestone2_rag_evaluation.md](milestone2_rag_evaluation.md), where every answer
appears alongside the exact sources it was given.

**The check that matters:** every factual claim in an answer should be verifiable
against that answer's own Sources table. A product named in the answer but
absent from Sources is a fabrication.

| Query | Accuracy | Completeness | Fluency | Notes |
|---|---|---|---|---|
| Q2 W10195416 dishwasher wheel |  |  |  |  |
| Q5 two people play together on the couch |  |  |  |  |
| Q7 quiet dishwasher under $400 |  |  |  |  |
| Q8 co-op switch game under $40 |  |  |  |  |
| Q9 why does my ice maker freeze up |  |  |  |  |

_(Any five queries may be used; these five span the tiers and include the two
clearest constraint cases.)_

### Key observations

_(Your reflection. The measured material available to draw on:)_

- Every answer stayed inside its provided sources; no fabricated products were
  observed across the 10 queries.
- Constraint handling worked where retrieval failed. On Q8 the model rejected a
  PS4 title, an Xbox title, and a $47.90 title, each with the specific
  constraint named.
- Latency was consistent: **0.43 to 1.24 s generation**, **0.87 to 1.5 s
  retrieval**, on contexts of **568 to 770 tokens**.

### Two limitations

**1. Retrieval sets a hard ceiling that RAG cannot lift.** The model sees 5
products out of 231,568. If the correct product ranks 6th it is invisible, and
no prompt recovers it. On Q10 (`gift for someone moving into their first
apartment`) the retrieved candidates were weak, so the generated answer could
only be as good as a weak candidate set. Most apparent "RAG failures" are
retrieval failures.

**2. The corpus cannot answer what it does not contain.** Price is missing for
about half of all products, so the model correctly but unhelpfully replies that
it cannot judge budget fit. Q9 is a diagnostic question ("why does my ice maker
freeze up") whose answer depends on reviews that may not discuss the cause at
all. Grounding rules make the model decline rather than invent, which is right,
but a decline is still not an answer.

_(Add a third if you prefer, or replace either with your own.)_

### Suggested improvements

_(Your suggestions. Candidates supported by the measurements:)_

- **Rerank before generation.** Fusion improves recall but still ranks by
  similarity. A cross-encoder over the top ~50 candidates would put better
  products in the 5 the model actually sees, addressing limitation 1 at its
  source.
- **Pre-filter on structured fields.** Price is now a numeric column. Parsing
  "under $400" into a filter before retrieval would enforce the constraint
  rather than relying on the model to notice it post hoc.
- **Increase k for complex queries.** Contexts averaged 650 tokens against a
  131,072-token window, so there is ample room to pass 10 or 15 products on
  queries with constraints, giving the model more to reject from.
- **Address embedding truncation.** 47.8% of documents exceed MiniLM's 256-token
  limit, so semantic retrieval never sees most of the review text it is meant to
  match against.
