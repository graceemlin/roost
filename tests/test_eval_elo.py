"""Unit tests for tools/eval_elo.py Elo and SGF scoring helpers."""

import importlib.util
import pathlib
import subprocess
import sys
from typing import Any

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


def test_infer_gen_arch_suffix_even_games_threads_and_stderr(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert eval_elo.infer_gen(pathlib.Path("gpu_gen0005.pt")) == 5
    assert eval_elo.infer_gen(pathlib.Path("gpu_gen0140_b6c64.pt")) == 140
    assert eval_elo.infer_gen(pathlib.Path("gpu_latest.pt")) is None

    cand = tmp_path / "c.pt"
    base = tmp_path / "b.pt"
    with pytest.raises(ValueError, match="even"):
        eval_elo.run_match(cand, base, games=3, threads=4, playouts=10)
    with pytest.raises(ValueError, match="threads"):
        eval_elo.run_match(cand, base, games=2, threads=0, playouts=10)

    seen_cmds: list[list[str]] = []

    def _ok_run(
        cmd: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(cmd)
        sgf_dir = pathlib.Path(kwargs["cwd"]) / "test_strength"
        sgf_dir.mkdir()
        (sgf_dir / "0.sgf").write_text("(;RE[B+1.5])", encoding="utf-8")
        (sgf_dir / "1.sgf").write_text("(;RE[W+1.5])", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(eval_elo.subprocess, "run", _ok_run)
    wdl = eval_elo.run_match(cand, base, games=2, threads=4, playouts=10)
    assert wdl == (2, 0, 0)
    assert len(seen_cmds[0]) == 7

    def _fail_run(
        cmd: list[str], **unused_kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        del unused_kwargs
        return subprocess.CompletedProcess(
            cmd, 2, stdout="", stderr="engine crash detail\n"
        )

    monkeypatch.setattr(eval_elo.subprocess, "run", _fail_run)
    with pytest.raises(subprocess.CalledProcessError):
        eval_elo.run_match(cand, base, games=2, threads=4, playouts=10)
    assert "engine crash detail" in capsys.readouterr().err
