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


def test_quarantine_collapsed_shards(tmp_path: pathlib.Path) -> None:
    cfg = _cfg(tmp_path / "run")
    cfg.shards_dir.mkdir(parents=True)
    for gen in (10, 13, 14, 15):
        (cfg.shards_dir / f"gen_{gen:04d}.npy").write_bytes(b"data")

    moved = train_loop.quarantine_collapsed_shards(cfg, first_bad_gen=14)
    assert moved == 2
    remaining = sorted(p.name for p in cfg.shards_dir.glob("gen_*.npy"))
    assert remaining == ["gen_0010.npy", "gen_0013.npy"]
    quarantined = sorted(
        p.name for p in (cfg.shards_dir / "quarantined").glob("gen_*.npy")
    )
    assert quarantined == ["gen_0014.npy", "gen_0015.npy"]


def test_audit_shard_reports_offboard_win_split(
    tmp_path: pathlib.Path,
) -> None:
    import numpy as np  # noqa: PLC0415

    shard = tmp_path / "gen_0001.npy"
    with shard.open("wb") as fout:
        for offb, win in [(10.0, 1.0), (5.0, 1.0), (-8.0, -1.0), (-4.0, 1.0)]:
            states = np.zeros((2, 9, 9, 9), dtype=np.float32)
            states[:, 8, :, :] = offb / 20.0
            pol = np.full((2, 83), 1.0 / 83.0, dtype=np.float32)
            wins = np.full((2,), win, dtype=np.float32)
            scores = np.zeros((2,), dtype=np.float32)
            np.save(fout, states)
            np.save(fout, pol)
            np.save(fout, wins)
            np.save(fout, scores)

    health = train_loop._audit_shard(shard)
    assert health["b_win_rate"] == 0.75
    assert health["b_win_pos_offb"] == 1.0
    assert health["b_win_neg_offb"] == 0.5


def test_load_state_initializes_fresh_gen0(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    monkeypatch.setattr(train_loop, "CKPT_DIR", ckpt)
    cfg = _cfg(tmp_path / "run")

    state = train_loop.load_state(cfg, init_pth=None, init_gen=0)
    assert state["completed_gen"] == 0
    assert state["total_games"] == 0
    assert pathlib.Path(state["latest_pt"]).exists()
    assert pathlib.Path(state["latest_pth"]).exists()
