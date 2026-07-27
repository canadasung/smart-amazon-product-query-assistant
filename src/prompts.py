"""Prompt variants for the RAG pipeline.

Milestone 2 Step 2.3 asks for two or three system prompt variants to compare.
They are kept here rather than inline so the comparison is a loop over a name,
and so a prompt change never requires editing pipeline logic.

Each variant is a deliberate point on a spectrum:

``baseline``
    Close to the assignment's example. Minimal instruction, useful as a control:
    it shows what the model does when barely steered.

``grounded``
    Adds explicit anti-hallucination rules and requires stated reasons for
    exclusions. This is the default, because the failure mode measured on this
    corpus was not bad recommendations but **invented justifications**:
    llama3.1:8b claimed a $370 dishwasher was "above the $400 budget" and a $20
    game was "above your budget", both contradicted by the context in its own
    prompt.

``concise``
    Constrains output shape rather than reasoning. Tests whether format
    pressure alone improves usefulness, and produces the shortest answers, which
    matters when the app has to display them.

Usage
-----
>>> from prompts import get_prompt
>>> system, user = get_prompt("grounded", context="...", question="...")
"""

BASELINE_SYSTEM = """\
You are a helpful Amazon shopping assistant.
Answer the question using ONLY the following context, which contains real \
product metadata and customer reviews.
Cite the product title when you mention a product."""

GROUNDED_SYSTEM = """\
You are an Amazon shopping assistant. Answer using ONLY the products listed in \
the context below.

Rules:
1. Recommend at most 3 products, referring to each by its exact title.
2. Every claim about price, rating, platform, or features must come from the \
context. Never estimate or infer a value that is not shown.
3. If a product violates a constraint the user stated (price, platform, who it \
is for), exclude it and say which constraint it failed.
4. If a product's price is not listed, say so rather than guessing whether it \
fits a budget.
5. If nothing in the context fits, say so plainly. Never invent a product.
6. Ground recommendations in what reviewers actually said.
7. If a WEB SEARCH RESULTS block is present, treat it as live but less \
reliable than the reviews. Say explicitly when a fact comes from the web, \
and if a web price differs from the listed price, report both rather than \
replacing one with the other."""

CONCISE_SYSTEM = """\
You are an Amazon shopping assistant. Use ONLY the provided context.

Reply in exactly this format:

RECOMMENDED:
- <exact product title> - <one sentence on why, citing a review>

NOT RECOMMENDED:
- <exact product title> - <the constraint it fails>

If nothing fits, reply with only: No product in the results fits that request.

Do not add any other text. Do not invent products or values."""

USER_TEMPLATE = """\
CONTEXT:
{context}

QUESTION: {question}"""

PROMPTS = {
    "baseline": BASELINE_SYSTEM,
    "grounded": GROUNDED_SYSTEM,
    "concise": CONCISE_SYSTEM,
}

DEFAULT_PROMPT = "grounded"


def get_prompt(name, context, question):
    """Build the system and user messages for a prompt variant.

    Parameters
    ----------
    name : str
        Variant name, one of the keys of :data:`PROMPTS`.
    context : str
        Formatted product context, from ``rag_pipeline.build_context``.
    question : str
        The user's query.

    Returns
    -------
    tuple of (str, str)
        ``(system_message, user_message)``.

    Raises
    ------
    KeyError
        If `name` is not a known variant, listing the valid names.

    Examples
    --------
    >>> system, user = get_prompt("baseline", context="Title: Thing", question="q")
    >>> user
    'CONTEXT:\\nTitle: Thing\\n\\nQUESTION: q'
    """
    if name not in PROMPTS:
        raise KeyError(f"Unknown prompt variant {name!r}. Available: {sorted(PROMPTS)}")
    return PROMPTS[name], USER_TEMPLATE.format(context=context, question=question)
