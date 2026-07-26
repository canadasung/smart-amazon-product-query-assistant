"""Tests for hybrid fusion.

Fusion logic is pure and testable without any index, which is where the subtle
bugs live: the two retrievers use incompatible score scales, so combining them
naively produces rankings dominated by whichever scale is larger.
"""

import pytest

from hybrid import (
    HybridSearch,
    _min_max,
    normalized_score_fusion,
    reciprocal_rank_fusion,
)

# --- reciprocal rank fusion ------------------------------------------------


def test_rrf_rewards_agreement_over_a_single_top_hit():
    """The core property: consensus beats one retriever's confidence.

    'b' is ranked 2nd by both retrievers. 'a' is ranked 1st by one and absent
    from the other. Two second places should beat one first place.
    """
    fused = reciprocal_rank_fusion([["a", "b"], ["c", "b"]])
    assert fused["b"] > fused["a"]


def test_rrf_ignores_score_magnitude():
    """Only ranks enter the calculation, which is the whole point.

    BM25 scores near 30 and cosine near 0.7 cannot be added meaningfully. RRF
    sidesteps that by never looking at either.
    """
    fused = reciprocal_rank_fusion([["x", "y", "z"]])
    assert fused["x"] > fused["y"] > fused["z"]


def test_rrf_k_dampens_the_top_rank_advantage():
    """Larger k flattens the gap between rank 1 and rank 2."""
    sharp = reciprocal_rank_fusion([["a", "b"]], rrf_k=0)
    flat = reciprocal_rank_fusion([["a", "b"]], rrf_k=60)
    assert sharp["a"] / sharp["b"] > flat["a"] / flat["b"]


def test_rrf_handles_an_empty_ranking():
    """One retriever returning nothing must not break fusion."""
    assert reciprocal_rank_fusion([[], ["a"]]) == {"a": pytest.approx(1 / 61)}


# --- weighted score fusion -------------------------------------------------


def test_min_max_scales_into_unit_range():
    """Normalization is what makes the two scales comparable at all."""
    scaled = _min_max([10.0, 20.0, 30.0])
    assert scaled[0] == pytest.approx(0.0)
    assert scaled[-1] == pytest.approx(1.0)


def test_min_max_handles_constant_scores():
    """A constant array has no spread; dividing by zero would produce NaN."""
    assert list(_min_max([5.0, 5.0, 5.0])) == [1.0, 1.0, 1.0]


def test_weighted_fusion_gives_both_retrievers_equal_influence():
    """The bug normalization exists to prevent.

    Raw BM25 scores run ~30 while cosine runs ~0.7, so naively summing them
    would let BM25 decide every ranking outright. After min-max, a document that
    tops one retriever and bottoms the other scores identically either way, so
    at alpha=0.5 neither scale has an advantage.
    """
    bm25 = [("a", 30.0), ("b", 29.0)]
    semantic = [("b", 0.9), ("a", 0.1)]

    fused = normalized_score_fusion((bm25, semantic), alpha=0.5)
    assert fused["a"] == pytest.approx(fused["b"])

    # Without normalization, BM25's magnitude alone would have picked 'a'.
    naive = {"a": 30.0 + 0.1, "b": 29.0 + 0.9}
    assert naive["a"] > naive["b"]


def test_alpha_shifts_the_balance():
    """alpha=1 is pure BM25, alpha=0 is pure semantic."""
    bm25 = [("a", 10.0), ("b", 0.0)]
    semantic = [("b", 1.0), ("a", 0.0)]
    assert normalized_score_fusion((bm25, semantic), alpha=1.0)["a"] > 0
    assert normalized_score_fusion((bm25, semantic), alpha=1.0)["b"] == 0
    assert normalized_score_fusion((bm25, semantic), alpha=0.0)["b"] > 0


def test_document_found_by_only_one_retriever_still_scores():
    """A strong single-retriever hit must remain reachable."""
    fused = normalized_score_fusion(([("only_bm25", 5.0)], []), alpha=0.5)
    assert fused["only_bm25"] > 0


# --- constructor validation ------------------------------------------------


def test_rejects_unknown_method():
    """A typo in the fusion method should fail loudly, not silently pick one."""
    with pytest.raises(ValueError, match="method must be"):
        HybridSearch(None, None, method="magic")


@pytest.mark.parametrize("alpha", [-0.1, 1.1])
def test_rejects_out_of_range_alpha(alpha):
    """alpha is a weight, so it must lie in [0, 1]."""
    with pytest.raises(ValueError, match=r"alpha must be in \[0, 1\]"):
        HybridSearch(None, None, method="weighted", alpha=alpha)
