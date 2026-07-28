"""Tests for document construction.

``build_document`` decides what the search engine can find, and four of the six
real defects found in this project lived here. Each test below corresponds to
one of them.
"""

import pandas as pd
import pytest

from download_data import MIN_DOC_CHARS, _field, build_document, validate_corpus


def make_product(**overrides):
    """Build a product record with sensible defaults.

    Parameters
    ----------
    **overrides
        Fields to replace in the default record.

    Returns
    -------
    dict
        A record shaped like one row of the products table.
    """
    product = {
        "parent_asin": "B000TEST01",
        "product_title": "ROVSUN Portable Ice Maker Countertop",
        "source_category": "Appliances",
        "main_category": "Industrial & Scientific",
        "store": "ROVSUN",
        "price": 129.99,
        "avg_rating": 3.7,
        "reviews": ["This ice maker works well and produces ice quickly." * 2],
        "review_titles": ["Great ice maker"],
        "helpful_votes": [5],
    }
    product.update(overrides)
    return product


# --- _field ----------------------------------------------------------------


@pytest.mark.parametrize("missing", [None, float("nan"), "", "   "])
def test_field_omits_missing_values(missing):
    """Missing fields produce nothing at all.

    Regression test for the defect that put ``Price: nan`` into 47,601 of 94,327
    Appliances documents. Python renders a float NaN as the string ``nan``, and
    BM25 then indexes it as an ordinary searchable word. No tokenizer cleanup
    removes it, because ``nan`` looks exactly like a real word.
    """
    assert _field("Price", missing) == ""


def test_field_formats_present_values():
    """Present values render as a labelled line."""
    assert _field("Price", 129.99) == "Price: 129.99\n"


# --- build_document --------------------------------------------------------


def test_no_price_line_when_price_is_missing():
    """The end-to-end version of the nan defect."""
    doc = build_document(make_product(price=float("nan")))
    assert "nan" not in doc
    assert "Price:" not in doc


def test_title_appears_exactly_once():
    """Regression test for the accidentally duplicated title.

    The title was interpolated twice, inflating every title term's BM25
    frequency by 43 percent and consuming roughly a quarter of the 256-token
    window that all-MiniLM-L6-v2 actually reads.
    """
    title = "ROVSUN Portable Ice Maker Countertop"
    assert build_document(make_product(product_title=title)).count(title) == 1


def test_source_category_is_the_category_line():
    """Amazon's main_category is unreliable, so the source file is the label.

    Only 27 percent of products in the Appliances file are labelled
    "Appliances" by Amazon; 45 percent say "Tools & Home Improvement".
    """
    doc = build_document(
        make_product(source_category="Video_Games", main_category="All Electronics")
    )
    assert "Category: Video Games\n" in doc
    assert "Department: All Electronics\n" in doc


def test_reviews_sorted_by_helpful_votes_descending():
    """The most useful reviews must survive the max_reviews cap."""
    doc = build_document(
        make_product(
            reviews=[
                "low vote review, padded out to clear min_len" + "." * 20,
                "high vote review, padded out to clear min_len" + "." * 20,
            ],
            review_titles=["low", "high"],
            helpful_votes=[1, 99],
        )
    )
    assert doc.index("(99 votes)") < doc.index("(1 votes)")


def test_respects_max_reviews():
    """The cap bounds document length, which bounds embedding truncation."""
    n = 30
    doc = build_document(
        make_product(
            reviews=[
                f"Review number {i} padded to clear the min_len filter." * 2
                for i in range(n)
            ],
            review_titles=[f"t{i}" for i in range(n)],
            helpful_votes=list(range(n)),
        ),
        max_reviews=5,
    )
    assert doc.count("votes)") == 5


def test_drops_short_reviews():
    """Short reviews are noise: 'Works great' appears 5,244 times in the data."""
    doc = build_document(
        make_product(
            reviews=["Works great", "Good", "x" * 100],
            review_titles=["a", "b", "c"],
            helpful_votes=[9, 9, 1],
        ),
        min_len=30,
    )
    assert doc.count("votes)") == 1


def test_removes_duplicate_reviews():
    """47,281 review texts appear more than once in the Appliances data."""
    text = "This is a duplicated review, long enough to clear min_len filtering."
    doc = build_document(
        make_product(
            reviews=[text, text, text],
            review_titles=["a", "b", "c"],
            helpful_votes=[3, 2, 1],
        )
    )
    assert doc.count("votes)") == 1


def test_mismatched_review_list_lengths_raise():
    """The three lists come from one GROUP BY and must stay aligned.

    Without ``strict=True`` zip would silently truncate to the shortest list,
    dropping reviews with no error.
    """
    with pytest.raises(ValueError):
        build_document(
            make_product(
                reviews=["a" * 50, "b" * 50],
                review_titles=["only one"],
                helpful_votes=[1, 2],
            )
        )


def test_handles_none_helpful_votes():
    """Null vote counts must not break sorting."""
    doc = build_document(
        make_product(
            reviews=["x" * 50, "y" * 50],
            review_titles=["a", "b"],
            helpful_votes=[None, 3],
        )
    )
    assert "votes)" in doc


# --- deterministic ordering ------------------------------------------------


def test_document_is_independent_of_review_order():
    """The corpus fingerprint depends on this, and it once did not hold.

    DuckDB's ``LIST()`` aggregate gives no ordering guarantee, and Python's sort
    is stable, so sorting on votes alone left tied reviews in whatever order
    they arrived. Rebuilding the corpus from identical inputs then produced
    different documents, changing the fingerprint and forcing a 40-minute
    re-embed. It also meant a fresh clone built a different corpus.

    Every review here has the same vote count, so ordering is decided entirely
    by the tiebreaker.
    """
    reviews = [f"review number {i} " + "z" * 40 for i in range(8)]
    titles = [f"title {i}" for i in range(8)]
    votes = [0] * 8

    forward = build_document(
        make_product(reviews=reviews, review_titles=titles, helpful_votes=votes)
    )
    reversed_ = build_document(
        make_product(
            reviews=reviews[::-1],
            review_titles=titles[::-1],
            helpful_votes=votes,
        )
    )
    shuffled_idx = [3, 7, 0, 5, 1, 6, 2, 4]
    shuffled = build_document(
        make_product(
            reviews=[reviews[i] for i in shuffled_idx],
            review_titles=[titles[i] for i in shuffled_idx],
            helpful_votes=votes,
        )
    )

    assert forward == reversed_ == shuffled


def test_review_cut_is_stable_when_ties_straddle_the_limit():
    """The expensive case: which reviews survive `max_reviews` must not vary.

    With more tied reviews than the cap, an unstable order changes *which*
    reviews reach the corpus, not merely their sequence.
    """
    reviews = [f"tied review {i:02d} " + "q" * 40 for i in range(30)]
    titles = [f"t{i:02d}" for i in range(30)]
    votes = [0] * 30

    a = build_document(
        make_product(reviews=reviews, review_titles=titles, helpful_votes=votes),
        max_reviews=5,
    )
    b = build_document(
        make_product(
            reviews=reviews[::-1],
            review_titles=titles[::-1],
            helpful_votes=votes,
        ),
        max_reviews=5,
    )
    assert a == b


def test_helpful_votes_still_outrank_the_tiebreaker():
    """Determinism must not cost the ranking that matters.

    The tiebreaker only applies within equal vote counts.
    """
    doc = build_document(
        make_product(
            reviews=["zzz low votes " + "a" * 40, "aaa high votes " + "b" * 40],
            review_titles=["zzz", "aaa"],
            helpful_votes=[1, 99],
        )
    )
    assert doc.index("high votes") < doc.index("low votes")


# --- validate_corpus -------------------------------------------------------


def corpus_frame(rows):
    """Build a minimal products DataFrame for validation tests."""
    return pd.DataFrame(rows)


def test_validate_corpus_accepts_a_healthy_corpus():
    """The happy path returns the frame unchanged."""
    df = corpus_frame(
        [
            {
                "parent_asin": "A1",
                "source_category": "Appliances",
                "doc_text": "x" * 100,
            },
            {
                "parent_asin": "A2",
                "source_category": "Video_Games",
                "doc_text": "y" * 100,
            },
        ]
    )
    assert validate_corpus(df, ["Appliances", "Video_Games"]) is df


def test_validate_corpus_rejects_duplicate_ids():
    """Duplicate parent_asin would double-count during hybrid fusion."""
    df = corpus_frame(
        [
            {
                "parent_asin": "A1",
                "source_category": "Appliances",
                "doc_text": "x" * 100,
            },
            {
                "parent_asin": "A1",
                "source_category": "Appliances",
                "doc_text": "y" * 100,
            },
        ]
    )
    with pytest.raises(ValueError, match="duplicate parent_asin"):
        validate_corpus(df, ["Appliances"])


def test_validate_corpus_rejects_empty_documents():
    """A near-empty document is an unretrievable product."""
    df = corpus_frame(
        [
            {
                "parent_asin": "A1",
                "source_category": "Appliances",
                "doc_text": "x" * 100,
            },
            {
                "parent_asin": "A2",
                "source_category": "Appliances",
                "doc_text": "x" * (MIN_DOC_CHARS - 1),
            },
        ]
    )
    with pytest.raises(ValueError, match="shorter than"):
        validate_corpus(df, ["Appliances"])


def test_validate_corpus_rejects_nan_fields():
    """The check that would have caught the Price: nan defect at build time."""
    df = corpus_frame(
        [
            {
                "parent_asin": "A1",
                "source_category": "Appliances",
                "doc_text": "Title: Thing\nPrice: nan\n\nReviews:\n- (1 votes) a: b",
            },
        ]
    )
    with pytest.raises(ValueError, match="rendered as 'nan'"):
        validate_corpus(df, ["Appliances"])


def test_validate_corpus_rejects_missing_category():
    """A category that contributed no products means the build went wrong."""
    df = corpus_frame(
        [
            {
                "parent_asin": "A1",
                "source_category": "Appliances",
                "doc_text": "x" * 100,
            },
        ]
    )
    with pytest.raises(ValueError, match="no products from requested categories"):
        validate_corpus(df, ["Appliances", "Video_Games"])


def test_validate_corpus_reports_all_problems_at_once():
    """Fixing one problem at a time across a 45-minute rebuild is painful."""
    df = corpus_frame(
        [
            {
                "parent_asin": "A1",
                "source_category": "Appliances",
                "doc_text": "Price: nan\n",
            },
            {
                "parent_asin": "A1",
                "source_category": "Appliances",
                "doc_text": "Price: nan\n",
            },
        ]
    )
    with pytest.raises(ValueError) as excinfo:
        validate_corpus(df, ["Appliances", "Video_Games"])
    message = str(excinfo.value)
    assert "duplicate parent_asin" in message
    assert "shorter than" in message
    assert "rendered as 'nan'" in message
    assert "no products from requested categories" in message


# --- regressions found by validate_corpus on the real corpus ---------------


@pytest.mark.parametrize("value", ["nan", "NaN", "none", "NULL", "n/a", "  nan  "])
def test_field_treats_missing_looking_strings_as_missing(value):
    """Missing-ness must be checked on the rendered string, not just the type.

    Three Video Games products carry the literal string ``"nan"`` as their store
    name. A float-only NaN check cannot catch that, so ``Store: nan`` reached the
    corpus. Found by validate_corpus, not by inspection.
    """
    assert _field("Store", value) == ""


def test_real_store_names_still_render():
    """The missing-string filter must not eat legitimate values."""
    assert _field("Store", "Nanoleaf") == "Store: Nanoleaf\n"
    assert _field("Store", "NANO") == "Store: NANO\n"


def test_no_nan_field_reaches_the_document():
    """End-to-end version of the string-nan defect."""
    doc = build_document(make_product(store="nan", price=float("nan")))
    assert ": nan" not in doc
    assert "Store:" not in doc
