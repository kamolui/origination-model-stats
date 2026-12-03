"""Project package for the credit model drift study.

The analytical code lives in the ``drift``, ``training`` and ``evaluation``
top-level packages under ``src/``; this module exposes the single local
entry point that runs the whole pipeline end to end: tests, the inference
analysis, and the simulated-drift scenario study.
"""

import sys


def main() -> None:
    """Run tests, then the full analysis and scenario pipelines, in order."""
    import pytest

    print("== 1/3 pytest ==")
    code = pytest.main(["-q"])
    if code != 0:
        sys.exit(code)

    print("\n== 2/3 drift + inference analysis (run_analysis) ==")
    from evaluation.analysis import main as run_analysis

    run_analysis([])

    print("\n== 3/3 simulated-drift scenario study (run_scenarios) ==")
    from evaluation.scenario_pipeline import main as run_scenarios

    run_scenarios([])

    print("\nAll green. See results/findings.md and results/scenario_findings.md.")


__all__ = ["main"]
