"""Tests for the shared tokenizer.

The tokenizer is used for both corpus construction and query processing. If the
two ever diverge, BM25 matching degrades silently with no error raised, so these
tests pin the contract rather than the implementation.
"""

import pytest

from utils import tokenize


def test_lowercases():
    """Queries and documents must match regardless of case."""
    assert tokenize("Stainless STEEL") == tokenize("stainless steel")


def test_strips_html_without_fusing_words():
    """HTML tags become separators, not deletions.

    Regression test for a real defect in the previous project's tokenizer, which
    removed punctuation without substituting a space. ``"great.<br />"`` became
    the token ``greatbr``, consuming the real word ``great`` and making the
    document unmatchable for a "great" query. 31 percent of documents contain
    HTML, so this affected a large slice of the corpus.
    """
    tokens = tokenize("It works great.<br /><br />Highly recommended!")
    assert "greatbr" not in tokens
    assert "br" not in tokens
    assert tokens == ["works", "great", "highly", "recommended"]


def test_splits_on_punctuation_rather_than_deleting_it():
    """Slashes and commas separate words instead of joining them."""
    assert tokenize("hot/cold water") == ["hot", "cold", "water"]


def test_removes_stopwords():
    """Common words carry no retrieval signal."""
    assert tokenize("the best of the machines") == ["best", "machines"]


def test_keeps_alphanumeric_model_numbers():
    """Part numbers are BM25's strongest signal and must survive intact."""
    assert "w10195416" in tokenize("Replacement W10195416 dishwasher wheel")
    assert "44lbs" in tokenize("Makes 44lbs of ice")


def test_drops_short_tokens_by_default():
    """Single characters are punctuation fragments, not terms."""
    assert tokenize("a - b stainless") == ["stainless"]


def test_min_token_len_is_configurable():
    """Callers can keep single characters when they matter."""
    assert "1" in tokenize("1 liter bottle", min_token_len=1)


def test_stopwords_can_be_kept():
    """The stopword filter is optional."""
    assert "the" in tokenize("the machine", remove_stopwords=False)


@pytest.mark.parametrize("value", [None, "", 42, [], float("nan")])
def test_non_strings_yield_empty_list(value):
    """Missing or malformed text must not raise during a 231k-document build."""
    assert tokenize(value) == []


def test_query_and_document_tokenize_identically():
    """The property BM25 correctness actually depends on."""
    document = "Title: Portable Ice Maker, Countertop<br />Great for parties!"
    query = "portable ice maker countertop"
    assert set(tokenize(query)) <= set(tokenize(document))
