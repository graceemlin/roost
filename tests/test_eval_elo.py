"""Unit tests for tools/eval_elo.py Elo and SGF scoring helpers."""

import importlib.util
import pathlib
import sys

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "eval_elo",
    pathlib.Path(__file__).resolve().parents[1] / "tools" / "eval_elo.py",
)
assert _SPEC is not None and _SPEC.loader is not None
eval_elo = importlib.util.module_from_spec(_SPEC)
sys.modules["eval_elo"] = eval_elo
_SPEC.loader.exec_module(eval_elo)


def test_score_to_elo_and_wilson_interval() -> None:
    assert eval_elo.score_to_elo(0.5) == pytest.approx(0.0)
    assert eval_elo.score_to_elo(0.75) == pytest.approx(190.85, abs=0.1)
    assert eval_elo.score_to_elo(0.0) is None
    assert eval_elo.score_to_elo(1.0) is None
    lo, hi = eval_elo.wilson_interval(75.0, 100)
    assert 0.65 < lo < 0.75 < hi < 0.85


def test_parse_match_sgfs_color_alternation_and_markdown(
    tmp_path: pathlib.Path,
) -> None:
    # Even IDs: model 1 is Black; odd IDs: model 1 is White.
    (tmp_path / "0.sgf").write_text("(;RE[B+3.5])", encoding="utf-8")  # m1 win
    (tmp_path / "1.sgf").write_text("(;RE[W+1.5])", encoding="utf-8")  # m1 win
    (tmp_path / "2.sgf").write_text("(;RE[0])", encoding="utf-8")  # draw
    (tmp_path / "3.sgf").write_text("(;RE[B+2.5])", encoding="utf-8")  # m1 loss

    wins, draws, losses = eval_elo.parse_match_sgfs(tmp_path)
    assert (wins, draws, losses) == (2, 1, 1)

    metrics = {5: {"total_games": 800, "val_total": 4.123}}
    rows = [
        eval_elo.build_row("Gen 0", 0, 0, 0, 0, metrics),
        eval_elo.build_row("Gen 5", 5, 75, 0, 25, metrics),
    ]
    md = eval_elo.format_markdown(rows, playouts=100)
    assert "Gen 0" in md and "anchor" in md
    assert "Gen 5" in md and "`75-0-25`" in md and "`+191`" in md

    ladder_rows = [
        eval_elo.build_row("Gen 0", 0, 0, 0, 0, metrics, cumulative_elo=0.0),
        eval_elo.build_row(
            "Gen 5", 5, 75, 0, 25, metrics, cumulative_elo=190.85
        ),
    ]
    ladder_md = eval_elo.format_markdown(ladder_rows, playouts=100, ladder=True)
    assert "Cumulative Elo" in ladder_md
    assert "`+191`" in ladder_md
