"""Shared pytest configuration.

Puts ``src/`` on the import path so tests can ``import utils`` the same way the
scripts do, without turning the project into an installable package.
"""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
