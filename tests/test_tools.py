"""Tests for the web search tool.

Network calls are not tested; the gating logic is. Getting the gate wrong is
what would actually hurt: searching on every query burns a limited free tier,
and never searching makes the tool pointless.
"""

import pytest

from tools import should_search

# --- when a search IS warranted -------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        "what is the current price of a countertop dishwasher",
        "is the ROVSUN ice maker still available",
        "latest model of the Whynter dishwasher",
        "has the COSTWAY dishwasher been discontinued",
        "any deal on nintendo switch games right now",
        "what came out in 2025 for the switch",
    ],
)
def test_recency_questions_trigger_search(query):
    """The corpus is a fixed snapshot and cannot answer anything live."""
    wanted, reason = should_search(query)
    assert wanted
    assert "current information" in reason


def test_price_question_triggers_search_when_the_corpus_lacks_prices():
    """The corpus's weakest field, null for about half of all products.

    Asking about budget when no retrieved product has a price is exactly the
    gap web search fills.
    """
    sources = [{"price": None}, {"price": float("nan")}, {"price": None}]
    wanted, reason = should_search("what is the cheapest option", sources)
    assert wanted
    assert "no listed price" in reason


# --- when it is NOT -------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        "quiet dishwasher for a small apartment",
        "co-op switch game for me and my 8 year old",
        "something to keep drinks cold in a dorm room",
        "W10195416 dishwasher wheel",
    ],
)
def test_ordinary_queries_do_not_trigger_search(query):
    """Most queries gain nothing from the web and would waste free-tier quota."""
    wanted, _ = should_search(query)
    assert not wanted


def test_price_question_does_not_search_when_the_corpus_has_prices():
    """If every retrieved product has a price, the corpus already answers it."""
    sources = [{"price": 289.99}, {"price": 309.99}]
    wanted, _ = should_search("what is the cheapest option under budget", sources)
    assert not wanted


def test_price_question_alone_does_not_search():
    """Without retrieved products there is no evidence of a gap to fill."""
    wanted, _ = should_search("cheap dishwasher")
    assert not wanted


def test_reason_is_always_returned():
    """The reason is surfaced in the app, so it must never be empty."""
    for query in ["current price", "quiet dishwasher"]:
        _, reason = should_search(query)
        assert reason
