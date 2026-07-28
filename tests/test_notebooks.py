"""Tests that notebooks cannot damage the shared corpus or drift from ``src/``.

Both failures happened. ``exploration.ipynb`` carried its own copy of
``_field`` and ``build_document``, and that copy fell behind ``src/``: it was
missing the ``_MISSING_STRINGS`` check that keeps the literal string ``nan`` out
of the corpus. The same notebook wrote ``PRODUCTS_FILE`` directly, so re-running
it for a sample look rebuilt the corpus with the stale logic, put ``Store: nan``
back into three documents, changed the corpus fingerprint, and left both search
indexes refusing to load against a 40-minute FAISS build.

Nothing raised. The notebook's own verification cell reported success, because
it checked only for ``Price: nan``.

These tests read the notebook JSON and need no kernel, no data, and no network.
"""

import ast
import json
import pathlib

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((REPO / "notebooks").glob("*.ipynb"))

# Combined artifacts. Both indexes are built against these exact files and embed
# their fingerprint, so rewriting one invalidates roughly 40 minutes of work.
PROTECTED = {
    "PRODUCTS_FILE",
    "MANIFEST_FILE",
    "TOKENIZED_CORPUS_FILE",
    "FAISS_INDEX_FILE",
    "FAISS_DOC_IDS_FILE",
}

# Calls that persist something. ``write_manifest`` takes no path argument and
# always writes MANIFEST_FILE, so calling it from a notebook is a write.
WRITE_CALLS = {"to_parquet", "to_csv", "to_feather", "write_index", "save_local"}
ALWAYS_WRITES = {"write_manifest"}


def code_cells(path):
    """Yield the source of every code cell in a notebook.

    Parameters
    ----------
    path : pathlib.Path
        Notebook file.

    Yields
    ------
    tuple of (int, str)
        Cell index and its concatenated source.
    """
    nb = json.loads(path.read_text())
    for i, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") == "code":
            yield i, "".join(cell.get("source", []))


def parsed_cells(path):
    """Yield the parsed AST of every syntactically valid code cell.

    Parameters
    ----------
    path : pathlib.Path
        Notebook file.

    Yields
    ------
    tuple of (int, ast.Module)
        Cell index and its parsed module.

    Notes
    -----
    Cells using IPython magics (``%timeit``, ``!ls``) are not valid Python and
    are skipped rather than failing the test.
    """
    for i, src in code_cells(path):
        try:
            yield i, ast.parse(src)
        except SyntaxError:
            continue


def _call_name(node):
    """Return the called function's bare name, or None."""
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return None


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_does_not_write_shared_artifacts(path):
    """A notebook must not overwrite the corpus, manifest, or either index.

    Exploration has to be safe to re-run. Writing a scratch copy under
    ``utils.SCRATCH_DIR`` is the supported way to persist from a notebook.
    """
    offences = []
    for i, tree in parsed_cells(path):
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = _call_name(node)
            if name in ALWAYS_WRITES:
                offences.append(f"cell {i}: {name}() writes MANIFEST_FILE")
            elif name in WRITE_CALLS:
                targets = {
                    a.id for a in ast.walk(node) if isinstance(a, ast.Name)
                } & PROTECTED
                for t in sorted(targets):
                    offences.append(f"cell {i}: {name}() writes {t}")

    assert not offences, (
        f"{path.name} writes shared artifacts:\n  "
        + "\n  ".join(offences)
        + "\nWrite to utils.SCRATCH_DIR instead. Only src/ builds the corpus."
    )


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_does_not_redefine_src_functions(path):
    """A notebook must import pipeline functions rather than copy them.

    A copied function drifts silently, and a notebook that both redefines and
    persists is how the corpus was rebuilt with pre-bugfix logic.
    """
    src_functions = set()
    for module in (REPO / "src").glob("*.py"):
        tree = ast.parse(module.read_text())
        src_functions |= {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}

    redefined = []
    for i, tree in parsed_cells(path):
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in src_functions:
                redefined.append(f"cell {i}: {node.name}()")

    assert not redefined, (
        f"{path.name} redefines functions that exist in src/:\n  "
        + "\n  ".join(redefined)
        + "\nImport them instead, so there is one implementation."
    )


def test_scratch_dir_is_inside_the_gitignored_data_tree():
    """The sandbox must not become committable clutter.

    ``data/processed/`` is gitignored wholesale, so anything a notebook writes
    under SCRATCH_DIR is ignored for free.
    """
    import sys

    sys.path.insert(0, str(REPO / "src"))
    from utils import PROCESSED_DATA_DIR, SCRATCH_DIR

    assert SCRATCH_DIR.parent == PROCESSED_DATA_DIR
    assert SCRATCH_DIR.name.startswith("_")
