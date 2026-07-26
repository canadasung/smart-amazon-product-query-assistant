"""Tests for context building and prompt selection.

Generation needs network, so these cover the deterministic parts: how products
become context, and how prompt variants are selected. Both are where a silent
mistake would degrade every answer without raising anything.
"""

import numpy as np
import pytest

from prompts import DEFAULT_PROMPT, PROMPTS, get_prompt
from rag_pipeline import RAGPipeline, build_context


def product(**overrides):
    """Build a retrieved-product record with sensible defaults."""
    row = {
        "parent_asin": "B000TEST01",
        "product_title": "COSTWAY Portable Countertop Dishwasher",
        "source_category": "Appliances",
        "price": 289.99,
        "avg_rating": 4.2,
        "score": 0.71,
        "doc_text": (
            "Title: COSTWAY Portable Countertop Dishwasher\n"
            "Price: 289.99\n\nReviews:\n"
            "- (5 votes) Very quiet: It is very quiet and fits our small kitchen.\n"
            "- (2 votes) Good value: Works well for two people.\n"
            "- (1 votes) Third review: Should not appear by default."
        ),
    }
    row.update(overrides)
    return row


# --- context building ------------------------------------------------------


def test_context_states_price_explicitly():
    """A stated price is what stops the model inventing one."""
    assert "$289.99" in build_context([product()])


def test_missing_price_says_so_rather_than_omitting_it():
    """The single most important line in the context builder.

    Measured on this corpus: llama3.1:8b claimed a $370 dishwasher was "above
    the $400 budget" and speculated that an unpriced item was "likely under
    $400". Saying "price not listed" explicitly gives the model something true
    to report instead of a gap to fill.
    """
    context = build_context([product(price=np.nan)])
    assert "price not listed" in context
    assert "nan" not in context


def test_missing_rating_says_so():
    """Same reasoning as price."""
    assert "no rating" in build_context([product(avg_rating=np.nan)])


def test_context_includes_the_asin_for_citation():
    """The prompt asks the model to cite products; ASIN is the stable id."""
    assert "B000TEST01" in build_context([product()])


def test_review_count_is_capped():
    """Every extra review costs prompt tokens against a daily budget."""
    context = build_context([product()], reviews=2)
    assert "Very quiet" in context
    assert "Should not appear" not in context


def test_reviews_are_truncated():
    """Bounds context growth on products with very long reviews."""
    long_review = "x" * 500
    row = product(doc_text=f"Title: T\n\nReviews:\n- (1 votes) T: {long_review}")
    assert len(build_context([row], review_chars=50)) < 300


def test_trimming_is_what_makes_the_budget_work():
    """Trimmed context must stay far below the full-document size.

    Full top-5 documents measured 4,000 to 6,000 tokens, which allowed only
    about 22 Groq calls per day. Trimming to roughly 600 tokens raised that to
    over 80.
    """
    context = build_context([product() for _ in range(5)])
    assert len(context) // 4 < 1200, "five products must stay well under 1200 tokens"


def test_handles_a_product_with_no_reviews():
    """Some products have no review long enough to survive filtering."""
    context = build_context([product(doc_text="Title: T\nPrice: 10.00\n")])
    assert "COSTWAY" in context
    assert "Customer reviews:" not in context


def test_products_are_separated():
    """The model must be able to tell where one product ends."""
    assert "\n\n" in build_context([product(), product(parent_asin="B000TEST02")])


# --- prompt variants -------------------------------------------------------


def test_three_variants_exist():
    """Step 2.3 asks for two or three system prompt variants to compare."""
    assert set(PROMPTS) == {"baseline", "grounded", "concise"}


def test_default_is_the_grounded_variant():
    """Grounding is the measured weakness, so it is the default."""
    assert DEFAULT_PROMPT == "grounded"


def test_variants_are_genuinely_different():
    """A comparison of near-identical prompts would tell you nothing."""
    systems = [PROMPTS[name] for name in PROMPTS]
    assert len(set(systems)) == len(systems)


def test_grounded_prompt_forbids_guessing_missing_values():
    """Directly targets the fabricated-price failure."""
    assert "not listed" in PROMPTS["grounded"]
    assert "never" in PROMPTS["grounded"].lower()


def test_user_message_carries_context_and_question():
    """Both must reach the model, clearly delimited."""
    _, user = get_prompt("baseline", context="CTX_HERE", question="Q_HERE")
    assert "CTX_HERE" in user
    assert "Q_HERE" in user


def test_unknown_prompt_lists_the_valid_names():
    """A typo should be self-correcting, as elsewhere in this project."""
    with pytest.raises(KeyError, match="baseline"):
        get_prompt("nonexistent", context="", question="")


# --- pipeline wiring -------------------------------------------------------


def test_unknown_retriever_lists_the_valid_names():
    """Same error style as the rest of the codebase."""
    with pytest.raises(KeyError, match="bm25"):
        RAGPipeline.load(retriever="magic")
