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
    assert [r.solver_t_wall for r in reports] == pytest.approx([0.0, 1.0, 2.0])
    assert [r.solver_mean for r in reports] == pytest.approx([0.0, 0.0, 1.0])
    md = eval_endgame.format_markdown(reports)
    assert "Settled Board" in md
    assert "Single Dame" in md
    assert "1-Stone Atari Gote" in md


def test_eval_endgame_checkpoint_with_skip_mcts_warns(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reports = eval_endgame.evaluate_suite(
        positions=(),
        run_mcts=False,
        require_oracle=False,
        checkpoint=tmp_path / "ignored.pth",
    )
    assert reports == []
    assert "--checkpoint is ignored" in capsys.readouterr().err


def test_eval_endgame_checkpoint_cli_and_loading(
    tmp_path: pathlib.Path,
) -> None:
    parsed = eval_endgame.build_arg_parser().parse_args(
        ["--checkpoint", str(tmp_path / "m.pth"), "--skip-mcts"]
    )
    assert parsed.checkpoint == str(tmp_path / "m.pth")

    with pytest.raises(FileNotFoundError):
        eval_endgame.load_checkpoint_model(tmp_path / "missing.pth")

    torch_mod = pytest.importorskip("torch")
    net_mod = pytest.importorskip("net")

    torch_mod.manual_seed(5)
    model = net_mod.build_net("v2", 9, num_filters=8, num_blocks=2)
    pth_path = tmp_path / "net_v2.pth"
    torch_mod.save(model.state_dict(), pth_path)

    loaded = eval_endgame.load_checkpoint_model(pth_path)
    assert isinstance(loaded, net_mod.NetV2)
    reports = eval_endgame.evaluate_suite(
        positions=eval_endgame.ENDGAME_SUITE[:1],
        step=1.0,
        run_mcts=True,
        mcts_playouts=4,
        require_oracle=False,
        checkpoint=pth_path,
    )
    assert len(reports) == 1
    assert reports[0].mcts_t_wall is not None
