"""Tests for category validation and the corpus staleness guard.

Both exist to turn silent or confusing failures into loud, actionable ones.
"""

import pytest

import utils
from utils import (
    VALID_CATEGORIES,
    check_fingerprint,
    corpus_content_hash,
    corpus_fingerprint,
    format_duration,
    meta_url,
    reviews_url,
    validate_categories,
)

# --- category validation ---------------------------------------------------


def test_accepts_known_categories():
    """The default corpus must validate."""
    assert validate_categories(["Appliances", "Video_Games"]) == [
        "Appliances",
        "Video_Games",
    ]


def test_rejects_spaces_instead_of_underscores():
    """The most likely typo, and previously the worst error message.

    Before validation existed, this surfaced as an ``http.client.InvalidURL``
    traceback, and only after other categories had already downloaded.
    """
    with pytest.raises(ValueError, match="Video_Games"):
        validate_categories(["Video Games"])


def test_suggests_close_matches():
    """A near-miss should say what was probably meant."""
    with pytest.raises(ValueError, match="Books"):
        validate_categories(["Bookz"])


def test_validates_before_any_download():
    """One bad name rejects the whole run, so nothing is downloaded first."""
    with pytest.raises(ValueError):
        validate_categories(["Appliances", "Not_A_Category"])


def test_valid_categories_is_complete():
    """All 34 published categories, each verified to resolve at BASE_URL."""
    assert len(VALID_CATEGORIES) == 34
    assert "Appliances" in VALID_CATEGORIES
    assert "Books" in VALID_CATEGORIES


def test_urls_use_the_documented_layout():
    """Review and metadata files live under different path prefixes."""
    assert reviews_url("Video_Games").endswith(
        "/review_categories/Video_Games.jsonl.gz"
    )
    assert meta_url("Video_Games").endswith(
        "/meta_categories/meta_Video_Games.jsonl.gz"
    )


# --- corpus fingerprint guard ----------------------------------------------


def test_fingerprint_summarizes_categories_and_size():
    """The fingerprint changes whenever the corpus meaningfully changes."""
    manifest = {"categories": ["Appliances", "Video_Games"], "n_products": 231568}
    assert corpus_fingerprint(manifest) == "Appliances+Video_Games@231568"


def test_fingerprint_distinguishes_category_sets():
    """Adding a category must invalidate an index built without it."""
    one = corpus_fingerprint({"categories": ["Appliances"], "n_products": 94319})
    two = corpus_fingerprint(
        {"categories": ["Appliances", "Video_Games"], "n_products": 231568}
    )
    assert one != two


def test_check_fingerprint_raises_on_mismatch(monkeypatch, tmp_path):
    """A stale index must refuse to load rather than search the wrong corpus."""
    manifest = tmp_path / "corpus_manifest.json"
    manifest.write_text('{"categories": ["Appliances"], "n_products": 94319}')
    monkeypatch.setattr(utils, "MANIFEST_FILE", manifest)

    with pytest.raises(RuntimeError, match="was built from corpus"):
        check_fingerprint("Appliances+Video_Games@231568", "BM25 index")


def test_check_fingerprint_passes_on_match(monkeypatch, tmp_path):
    """A matching index loads without complaint."""
    manifest = tmp_path / "corpus_manifest.json"
    manifest.write_text('{"categories": ["Appliances"], "n_products": 94319}')
    monkeypatch.setattr(utils, "MANIFEST_FILE", manifest)

    # Returns None on success. The assertion is that it does not raise.
    assert check_fingerprint("Appliances@94319", "BM25 index") is None


def test_check_fingerprint_tolerates_missing_manifest(monkeypatch, tmp_path):
    """Deliberate: indexes built before manifests existed still load.

    The tradeoff is that deleting corpus_manifest.json silently disables the
    guard, which is why download_data.py always rewrites it.
    """
    monkeypatch.setattr(utils, "MANIFEST_FILE", tmp_path / "does_not_exist.json")
    assert check_fingerprint("anything@1", "BM25 index") is None


# --- content hashing -------------------------------------------------------


def test_fingerprint_includes_content_hash():
    """A doc_text change must be visible in the fingerprint."""
    manifest = {
        "categories": ["Appliances"],
        "n_products": 94319,
        "doc_text_sha": "abc123def456",
    }
    assert corpus_fingerprint(manifest) == "Appliances@94319#abc123def456"


def test_fingerprint_detects_content_change_at_identical_size():
    """The gap the hash exists to close.

    Editing build_document changes every document while leaving the category
    list and product count untouched, so categories@count alone cannot see it.
    """
    before = corpus_fingerprint(
        {"categories": ["Appliances"], "n_products": 94319, "doc_text_sha": "aaaa"}
    )
    after = corpus_fingerprint(
        {"categories": ["Appliances"], "n_products": 94319, "doc_text_sha": "bbbb"}
    )
    assert before != after


def test_fingerprint_omits_hash_when_absent():
    """Manifests written before content hashing still produce a fingerprint."""
    assert (
        corpus_fingerprint({"categories": ["Appliances"], "n_products": 94319})
        == "Appliances@94319"
    )


def test_check_fingerprint_accepts_pre_hash_index(monkeypatch, tmp_path):
    """An index saved before hashing existed loads on the parts it does carry."""
    manifest = tmp_path / "corpus_manifest.json"
    manifest.write_text(
        '{"categories": ["Appliances"], "n_products": 94319, "doc_text_sha": "xyz"}'
    )
    monkeypatch.setattr(utils, "MANIFEST_FILE", manifest)

    # No #sha on the stored side, so only categories and count are compared.
    assert check_fingerprint("Appliances@94319", "BM25 index") is None


def test_check_fingerprint_still_rejects_pre_hash_index_on_real_mismatch(
    monkeypatch, tmp_path
):
    """Backward compatibility must not weaken the category and count check."""
    manifest = tmp_path / "corpus_manifest.json"
    manifest.write_text(
        '{"categories": ["Appliances"], "n_products": 94319, "doc_text_sha": "xyz"}'
    )
    monkeypatch.setattr(utils, "MANIFEST_FILE", manifest)

    with pytest.raises(RuntimeError, match="was built from corpus"):
        check_fingerprint("Appliances+Video_Games@231568", "BM25 index")


def test_content_hash_is_order_independent(tmp_path):
    """A reordered corpus is not a stale corpus.

    Both indexes store doc_id explicitly, so row order in products.parquet does
    not affect correctness. Making the hash order-sensitive would cause spurious
    40-minute rebuilds.
    """
    import pandas as pd

    a = tmp_path / "a.parquet"
    b = tmp_path / "b.parquet"
    docs = [f"document number {i}" for i in range(500)]
    pd.DataFrame({"doc_text": docs}).to_parquet(a, index=False)
    pd.DataFrame({"doc_text": docs[::-1]}).to_parquet(b, index=False)

    assert corpus_content_hash(a) == corpus_content_hash(b)


def test_content_hash_changes_with_content(tmp_path):
    """A single edited document must change the hash."""
    import pandas as pd

    a = tmp_path / "a.parquet"
    b = tmp_path / "b.parquet"
    docs = [f"document number {i}" for i in range(500)]
    pd.DataFrame({"doc_text": docs}).to_parquet(a, index=False)
    docs[7] = "Price: nan"
    pd.DataFrame({"doc_text": docs}).to_parquet(b, index=False)

    assert corpus_content_hash(a) != corpus_content_hash(b)


def test_content_hash_returns_none_for_missing_file(tmp_path):
    """A missing corpus disables the check rather than crashing."""
    assert corpus_content_hash(tmp_path / "nope.parquet") is None


# --- build timing ----------------------------------------------------------


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (8.25, "8.2s"),
        (59.9, "59.9s"),
        (60, "1m 00s"),
        (74, "1m 14s"),
        (1394, "23m 14s"),
        (3600, "1h 00m"),
        (3780, "1h 03m"),
    ],
)
def test_format_duration_picks_readable_units(seconds, expected):
    """Build stages span seconds to hours, so one unit does not serve all.

    1394 s is the measured embedding time for the current corpus.
    """
    assert format_duration(seconds) == expected


def test_format_duration_pads_seconds_so_times_align():
    """Unpadded seconds make a column of timings hard to compare."""
    assert format_duration(65) == "1m 05s"
