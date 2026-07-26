"""Tests for category validation and the corpus staleness guard.

Both exist to turn silent or confusing failures into loud, actionable ones.
"""

import pytest

import utils
from utils import (
    VALID_CATEGORIES,
    check_fingerprint,
    corpus_fingerprint,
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

    check_fingerprint("Appliances@94319", "BM25 index")


def test_check_fingerprint_tolerates_missing_manifest(monkeypatch, tmp_path):
    """Deliberate: indexes built before manifests existed still load.

    The tradeoff is that deleting corpus_manifest.json silently disables the
    guard, which is why download_data.py always rewrites it.
    """
    monkeypatch.setattr(utils, "MANIFEST_FILE", tmp_path / "does_not_exist.json")
    check_fingerprint("anything@1", "BM25 index")
