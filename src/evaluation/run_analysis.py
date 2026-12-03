"""Command-line entry point for the full drift analysis.

Usage::

    uv run python src/evaluation/run_analysis.py
    uv run python src/evaluation/run_analysis.py --bootstrap 500 --null 500
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running this file directly without installing the project.
SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evaluation.analysis import main  # noqa: E402

if __name__ == "__main__":
    main()
