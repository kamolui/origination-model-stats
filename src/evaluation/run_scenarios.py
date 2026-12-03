"""Command-line entry point for the simulated-drift scenario study.

Usage::

    uv run python src/evaluation/run_scenarios.py
    uv run python src/evaluation/run_scenarios.py --seeds 5 --null 500
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evaluation.scenario_pipeline import main  # noqa: E402

if __name__ == "__main__":
    main()
