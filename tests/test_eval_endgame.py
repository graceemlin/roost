"""Unit tests for the exact 9x9 endgame thermograph eval script."""

import importlib.util
import pathlib
import sys

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "eval_endgame",
    pathlib.Path(__file__).resolve().parents[1] / "tools" / "eval_endgame.py",
)
assert _SPEC is not None and _SPEC.loader is not None
eval_endgame = importlib.util.module_from_spec(_SPEC)
sys.modules["eval_endgame"] = eval_endgame
_SPEC.loader.exec_module(eval_endgame)


def test_endgame_suite_builders_and_exact_probes() -> None:
    """Verifies legal setup moves, C++ parity, and exact thermographs."""
    reports = eval_endgame.evaluate_suite(
        positions=eval_endgame.ENDGAME_SUITE[:3],
        step=0.5,
        run_mcts=False,
        require_oracle=False,
    )
    eval_endgame.check_reports(reports, step=0.5, require_oracle=False)
    assert [r.solver_t_wall for r in reports] == pytest.approx(
        [0.0, 0.75, 1.75]
    )
    assert [r.solver_mean for r in reports] == pytest.approx([0.0, 0.0, 1.0])
    md = eval_endgame.format_markdown(reports)
    assert "Settled Board" in md
    assert "Single Dame" in md
    assert "1-Stone Atari Gote" in md
