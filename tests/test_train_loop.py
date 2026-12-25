"""Unit tests for the tools/train_loop.py collapse guard."""

import importlib.util
import json
import pathlib
import sys

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "train_loop",
    pathlib.Path(__file__).resolve().parents[1] / "tools" / "train_loop.py",
)
assert _SPEC is not None and _SPEC.loader is not None
train_loop = importlib.util.module_from_spec(_SPEC)
sys.modules["train_loop"] = train_loop
_SPEC.loader.exec_module(train_loop)


def _cfg(run_dir: pathlib.Path) -> "train_loop.RunConfig":
    return train_loop.RunConfig(
        run_dir=run_dir,
        ckpt_prefix="t",
        threads=104,
        selfplay_procs=1,
        games_scale=1.0,
        cpu_workers=1,
        max_window_bytes=1,
    )


def _write_metrics(
    cfg: "train_loop.RunConfig", bwins: dict[int, float]
) -> None:
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    with cfg.metrics_path.open("w", encoding="utf-8") as fout:
        for gen, bwin in bwins.items():
            fout.write(json.dumps({"gen": gen, "b_win_rate": bwin}) + "\n")


def test_detect_collapse_triggers_and_picks_prior_milestone(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    monkeypatch.setattr(train_loop, "CKPT_DIR", ckpt)
    for gen in (5, 10, 15):
        (ckpt / f"t_gen{gen:04d}.pt").write_bytes(b"x")
        (ckpt / f"t_gen{gen:04d}.pth").write_bytes(b"x")
    cfg = _cfg(tmp_path / "run")

    # Healthy history: no collapse.
    _write_metrics(cfg, dict.fromkeys(range(7, 20), 0.3))
    assert train_loop.detect_collapse(cfg, {}, 6, 0.08) is None

    # 5 one-sided gens is below patience 6; a single healthy gen resets.
    bwins = dict.fromkeys(range(7, 14), 0.3)
    bwins.update(dict.fromkeys(range(14, 19), 0.01))
    _write_metrics(cfg, bwins)
    assert train_loop.detect_collapse(cfg, {}, 6, 0.08) is None

    # 6 consecutive one-sided gens (14..19) -> collapse, roll back to gen 10
    # (gen 13's model produced gen 14's data; newest milestone <= 13 is 10).
    bwins[19] = 0.0
    _write_metrics(cfg, bwins)
    result = train_loop.detect_collapse(cfg, {}, 6, 0.08)
    assert result is not None
    assert result["first_bad_gen"] == 14
    assert result["detected_at_gen"] == 19
    assert result["rollback"]["gen"] == 10

    # Both tails count as one-sided (White collapse too).
    _write_metrics(cfg, dict.fromkeys(range(30, 36), 0.97))
    assert train_loop.detect_collapse(cfg, {}, 6, 0.08) is not None

    # Gens up to a cleared collapse are ignored; patience 0 disables.
    state = {"collapse_cleared_at_gen": 32}
    assert train_loop.detect_collapse(cfg, state, 6, 0.08) is None
    assert train_loop.detect_collapse(cfg, {}, 0, 0.08) is None
