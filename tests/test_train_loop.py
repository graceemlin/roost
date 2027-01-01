"""Unit tests for the tools/train_loop.py collapse guard."""

import importlib.util
import io
import json
import os
import pathlib
import pickle
import subprocess
import sys
import types
from typing import Any

import pytest

import generate_data
import train_net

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
    for gen in (5, 10, 13, 15):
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

    # 6 consecutive one-sided gens (14..19) -> collapse, roll back to gen 10.
    # Checkpoint 13 made gen 14's bad data, so rollback skips 13 (<= 12).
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
    assert state["channels"] == 48
    assert state["num_blocks"] == 4
    assert pathlib.Path(state["latest_pt"]).exists()
    assert pathlib.Path(state["latest_pth"]).exists()
    assert train_loop.checkpoint_arch_spec(
        pathlib.Path(state["latest_pth"])
    ) == ("v1", 48, 4)


def test_schedule_for_gen_bumps_lr_after_arch_upgrade() -> None:
    # Normally gen 136 runs at 1e-4.
    assert train_loop.schedule_for_gen(136).lr == pytest.approx(1e-4)
    # After an architecture upgrade at gen 135, lr stays at 2.5e-4 for 30 gens.
    assert train_loop.schedule_for_gen(
        136, arch_start_gen=135
    ).lr == pytest.approx(2.5e-4)
    assert train_loop.schedule_for_gen(
        165, arch_start_gen=135
    ).lr == pytest.approx(2.5e-4)
    # Decays back to 1e-4 at gen 166.
    assert train_loop.schedule_for_gen(
        166, arch_start_gen=135
    ).lr == pytest.approx(1e-4)


def test_warm_start_architecture_and_arch_aware_rollback(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    monkeypatch.setattr(train_loop, "CKPT_DIR", ckpt)

    # Start with an existing 4x48 checkpoint at Gen 135.
    old_pth = ckpt / "t_gen0135.pth"
    old_pt = ckpt / "t_gen0135.pt"
    train_loop.init_fresh_checkpoint(old_pth, old_pt, channels=48, num_blocks=4)
    assert train_loop.checkpoint_arch_spec(old_pth) == ("v1", 48, 4)

    cfg_wide = train_loop.RunConfig(
        run_dir=tmp_path / "run",
        ckpt_prefix="t",
        threads=104,
        selfplay_procs=1,
        games_scale=1.0,
        cpu_workers=1,
        max_window_bytes=10_000_000,
        promote_envgo=False,
        channels=64,
        num_blocks=6,
    )
    state = {
        "completed_gen": 135,
        "total_games": 71132,
        "latest_pt": str(old_pt),
        "latest_pth": str(old_pth),
    }

    # Growing architecture uses function-preserving Net2Net without needing
    # replay shards.
    upgraded = train_loop.warm_start_architecture(
        cfg_wide, state, epochs=1, lr=1e-3, samples_per_epoch=1
    )
    new_pth = pathlib.Path(upgraded["latest_pth"])
    assert new_pth.name == "t_gen0135_b6c64.pth"
    assert train_loop.checkpoint_arch_spec(new_pth) == ("v1", 64, 6)
    assert train_loop.checkpoint_arch_spec(old_pth) == ("v1", 48, 4)
    assert upgraded["arch_start_gen"] == 135
    assert upgraded["channels"] == 64
    assert upgraded["num_blocks"] == 6
    assert len(upgraded["arch_upgrades"]) == 1
    assert upgraded["arch_upgrades"][0]["method"] == "net2net"

    # Shrinking falls back to shard warm-start and fails clearly without shards.
    cfg_shrink = train_loop.RunConfig(
        run_dir=tmp_path / "run_shrink",
        ckpt_prefix="t",
        threads=104,
        selfplay_procs=1,
        games_scale=1.0,
        cpu_workers=1,
        max_window_bytes=10_000_000,
        promote_envgo=False,
        channels=48,
        num_blocks=4,
    )
    with pytest.raises(RuntimeError, match="no shards"):
        train_loop.warm_start_architecture(
            cfg_shrink,
            dict(upgraded),
            epochs=1,
            lr=1e-3,
            samples_per_epoch=1,
            allow_arch_downgrade=True,
        )

    # Re-running warm_start_architecture is a no-op when shapes match.
    same = train_loop.warm_start_architecture(
        cfg_wide, upgraded, epochs=1, lr=1e-3, samples_per_epoch=1
    )
    assert len(same["arch_upgrades"]) == 1

    # Collapse starting at gen 136 means the gen 135 anchor made bad data, so
    # rollback does not pick gen 135 (no 6x64 milestone exists <= 134).
    _write_metrics(cfg_wide, dict.fromkeys(range(136, 142), 0.01))
    collapse_136 = train_loop.detect_collapse(cfg_wide, upgraded, 6, 0.08)
    assert collapse_136 is not None
    assert collapse_136["rollback"] is None

    # If gen 136 is healthy and collapse starts at gen 137, rollback skips
    # broken gen 136 and old 4x48 gen 135 to pick the 6x64 gen 135 anchor.
    bad_136_pth = ckpt / "t_gen0136.pth"
    bad_136_pt = ckpt / "t_gen0136.pt"
    train_loop.init_fresh_checkpoint(
        bad_136_pth, bad_136_pt, channels=64, num_blocks=6
    )
    metrics_137 = {136: 0.45}
    metrics_137.update(dict.fromkeys(range(137, 143), 0.01))
    _write_metrics(cfg_wide, metrics_137)
    collapse = train_loop.detect_collapse(cfg_wide, upgraded, 6, 0.08)
    assert collapse is not None
    assert collapse["rollback"] is not None
    assert collapse["rollback"]["gen"] == 135
    assert collapse["rollback"]["pth"].endswith("t_gen0135_b6c64.pth")


def test_audit_shard_rejects_empty_and_zero_example_shards(
    tmp_path: pathlib.Path,
) -> None:
    import numpy as np  # noqa: PLC0415

    empty_shard = tmp_path / "empty.npy"
    empty_shard.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        train_loop._audit_shard(empty_shard)

    zero_rows = tmp_path / "zero_rows.npy"
    with zero_rows.open("wb") as fout:
        np.save(fout, np.zeros((0, 9, 9, 9), dtype=np.float32))
        np.save(fout, np.zeros((0, 83), dtype=np.float32))
        np.save(fout, np.zeros((0,), dtype=np.float32))
        np.save(fout, np.zeros((0,), dtype=np.float32))
    with pytest.raises(ValueError, match="no training examples"):
        train_loop._audit_shard(zero_rows)


def test_harvest_selfplay_uses_exact_quota_and_captures_stderr(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = train_loop.RunConfig(
        run_dir=tmp_path / "run",
        ckpt_prefix="t",
        threads=104,
        selfplay_procs=2,
        games_scale=1.0,
        cpu_workers=1,
        max_window_bytes=1,
    )
    sched = train_loop.GenSchedule(5, 20, 100, 80, 40, 4, 1e-3, 2, 10)
    cmds: list[list[str]] = []
    signaled: list[int] = []

    class _FakeProc:
        """Minimal Popen double for self-play quota and stderr tests."""

        def __init__(self, rc: int) -> None:
            self.returncode = rc

        def poll(self) -> int:
            return self.returncode

        def send_signal(self, sig: int) -> None:
            signaled.append(sig)

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            return self.returncode

        def kill(self) -> None:
            return None

    def _ok_popen(cmd: list[str], **kwargs: Any) -> _FakeProc:
        cmds.append(cmd)
        quota = int(cmd[3])
        out_dir = pathlib.Path(cmd[7])
        for idx in range(quota):
            (out_dir / f"g_{idx}.sgf").write_text(
                "(;GM[1]SZ[9];B[aa];W[]RE[B+1])\n", encoding="utf-8"
            )
        assert kwargs["stderr"] is not subprocess.DEVNULL
        return _FakeProc(0)

    monkeypatch.setattr(train_loop.subprocess, "Popen", _ok_popen)
    sgf_dir = cfg.sgf_root / "gen_0001"
    kept, _ = train_loop.harvest_selfplay(cfg, "m.pt", sgf_dir, sched, gen=1)
    assert kept == 6
    assert [cmd[3] for cmd in cmds] == ["3", "3"]
    assert not signaled
    assert (cfg.logs_dir / "selfplay_gen0001_p0.log").exists()
    assert (cfg.logs_dir / "selfplay_gen0001_p1.log").exists()

    def _fail_popen(cmd: list[str], **kwargs: Any) -> _FakeProc:
        del cmd
        err_file = kwargs["stderr"]
        err_file.write(b"fatal: CUDA out of memory\n")
        err_file.flush()
        return _FakeProc(1)

    monkeypatch.setattr(train_loop.subprocess, "Popen", _fail_popen)
    with pytest.raises(RuntimeError, match="failed"):
        train_loop.harvest_selfplay(cfg, "m.pt", sgf_dir, sched, gen=2)
    out = capsys.readouterr().out
    assert "CUDA out of memory" in out


def test_run_train_net_streams_log_and_prints_tail_on_failure(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = _cfg(tmp_path / "run")
    lines = [f"err line {idx}\n" for idx in range(60)]

    class _FailTrainProc:
        """Minimal Popen double returning 60 output lines and exit code 1."""

        def __init__(self) -> None:
            self.stdout = io.StringIO("".join(lines))
            self.returncode: int | None = None

        def poll(self) -> int | None:
            return self.returncode

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            self.returncode = 1
            return 1

    def _fake_popen(*unused_args: Any, **unused_kwargs: Any) -> _FailTrainProc:
        del unused_args, unused_kwargs
        return _FailTrainProc()

    monkeypatch.setattr(train_loop.subprocess, "Popen", _fake_popen)
    log_path = cfg.logs_dir / "train_net_gen0003.log"
    with pytest.raises(subprocess.CalledProcessError):
        train_loop._run_train_net(
            cfg=cfg,
            prefix=cfg.tmp_ckpt_dir / "gen_0003_e",
            prev_pth=None,
            epochs=2,
            lr=1e-3,
            samples_per_epoch=10,
            include_prob=1.0,
            seed=1003,
            log_path=log_path,
        )
    assert log_path.exists()
    assert len(log_path.read_text(encoding="utf-8").splitlines()) == 60
    captured = capsys.readouterr().out
    assert "err line 59" in captured
    assert "err line 10" in captured
    assert "err line 0\n" not in captured


def test_resolve_target_arch_inherits_on_resume_and_rejects_downgrade(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    monkeypatch.setattr(train_loop, "CKPT_DIR", ckpt)
    run_dir = tmp_path / "run"

    # Fresh run without flags uses the default 4x48 shape.
    assert train_loop._resolve_target_arch_spec(
        run_dir, "t", None, 0, None, None, None
    ) == ("v1", 48, 4)

    # Resuming a 6x64 state without flags inherits 6x64.
    run_dir.mkdir(parents=True)
    (run_dir / "state.json").write_text(
        json.dumps(
            {
                "completed_gen": 135,
                "latest_pth": str(ckpt / "t_gen0135_b6c64.pth"),
                "channels": 64,
                "num_blocks": 6,
            }
        ),
        encoding="utf-8",
    )
    assert train_loop._resolve_target_arch_spec(
        run_dir, "t", None, 0, None, None, None
    ) == ("v1", 64, 6)
    assert train_loop._resolve_target_arch_spec(
        run_dir, "t", None, 0, None, 96, None
    ) == ("v1", 96, 6)

    # Shrinking channels or blocks fails without allow_arch_downgrade.
    cfg_small = _cfg(run_dir)
    state = {
        "completed_gen": 135,
        "latest_pth": str(ckpt / "t_gen0135_b6c64.pth"),
        "channels": 64,
        "num_blocks": 6,
    }
    with pytest.raises(RuntimeError, match="downgrade"):
        train_loop.warm_start_architecture(cfg_small, state)


def test_parse_val_metrics_rejects_empty_or_non_finite() -> None:
    with pytest.raises(RuntimeError, match="no finite validation metrics"):
        train_loop._parse_val_metrics([])
    with pytest.raises(RuntimeError, match="no finite validation metrics"):
        train_loop._parse_val_metrics(
            ["val epoch 0: total=nan policy=nan win=nan score=nan"]
        )
    ep, metrics = train_loop._parse_val_metrics(
        [
            "val epoch 0: total=2.5 policy=1.5 win=0.5 score=0.5",
            "val epoch 1: total=nan policy=nan win=nan score=nan",
        ]
    )
    assert ep == 0
    assert metrics["val_total"] == pytest.approx(2.5)


def test_handle_collapse_quarantines_checkpoints_and_rolls_back_envgo(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    monkeypatch.setattr(train_loop, "CKPT_DIR", ckpt)
    cfg = _cfg(tmp_path / "run")
    cfg.shards_dir.mkdir(parents=True)

    rb_pt = ckpt / "t_gen0010.pt"
    rb_pth = ckpt / "t_gen0010.pth"
    rb_pt.write_bytes(b"good-pt")
    rb_pth.write_bytes(b"good-pth")
    (ckpt / "t_gen0013.pt").write_bytes(b"bad-src-pt")
    (ckpt / "t_gen0014.pt").write_bytes(b"bad-pt")
    (ckpt / "t_gen0014.pth").write_bytes(b"bad-pth")
    (ckpt / "t_gen0015_b6c64.pt").write_bytes(b"bad-anchor-pt")
    (ckpt / "envgo_0.pt").write_bytes(b"stale-pt")
    (ckpt / "envgo_0.pth").write_bytes(b"stale-pth")
    (cfg.shards_dir / "gen_0014.npy").write_bytes(b"bad-shard")

    collapse = {
        "detected_at_gen": 19,
        "first_bad_gen": 14,
        "b_win_rates": [0.0] * 6,
        "rollback": {"gen": 10, "pt": str(rb_pt), "pth": str(rb_pth)},
    }
    state: dict[str, Any] = {
        "completed_gen": 19,
        "latest_pt": str(ckpt / "t_gen0014.pt"),
        "latest_pth": str(ckpt / "t_gen0014.pth"),
    }
    with pytest.raises(SystemExit) as exc_info:
        train_loop._handle_collapse(cfg, state, collapse, 6, 0.08)
    assert exc_info.value.code == 3
    assert (ckpt / "t_latest.pt").read_bytes() == b"good-pt"
    assert (ckpt / "t_latest.pth").read_bytes() == b"good-pth"
    assert (ckpt / "envgo_0.pt").read_bytes() == b"good-pt"
    assert (ckpt / "envgo_0.pth").read_bytes() == b"good-pth"
    assert (ckpt / "t_gen0010.pt").exists()
    assert not (ckpt / "t_gen0013.pt").exists()
    assert not (ckpt / "t_gen0014.pt").exists()
    assert not (ckpt / "t_gen0015_b6c64.pt").exists()
    quarantined = sorted(p.name for p in (ckpt / "quarantined").iterdir())
    assert quarantined == [
        "t_gen0013.pt",
        "t_gen0014.pt",
        "t_gen0014.pth",
        "t_gen0015_b6c64.pt",
    ]
    assert state["collapse"]["quarantined_checkpoints"] == 4


def test_legacy_8x_shard_state_migration_and_window_scaling(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    monkeypatch.setattr(train_loop, "CKPT_DIR", ckpt)
    pt = ckpt / "t_gen0150.pt"
    pth = ckpt / "t_gen0150.pth"
    pt.write_bytes(b"pt")
    pth.write_bytes(b"pth")

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    # Legacy state.json has no unaugmented_since_gen key.
    (run_dir / "state.json").write_text(
        json.dumps(
            {
                "completed_gen": 150,
                "total_games": 50000,
                "latest_pt": str(pt),
                "latest_pth": str(pth),
            }
        ),
        encoding="utf-8",
    )
    cfg = train_loop.RunConfig(
        run_dir=run_dir,
        ckpt_prefix="t",
        threads=104,
        selfplay_procs=1,
        games_scale=1.0,
        cpu_workers=1,
        max_window_bytes=2000,
    )
    resumed = train_loop.load_state(cfg, init_pth=None, init_gen=0)
    assert resumed["unaugmented_since_gen"] == 151

    # Explicit marker is preserved across later resumes.
    resumed["unaugmented_since_gen"] = 140
    train_loop.save_state(cfg, resumed)
    resumed_again = train_loop.load_state(cfg, init_pth=None, init_gen=0)
    assert resumed_again["unaugmented_since_gen"] == 140

    # Legacy 8x shard (8000 bytes -> 1000 effective) + new 1x shard (1000 bytes)
    # fit inside max_window_bytes=2000 with include_prob == 1.0.
    cfg.shards_dir.mkdir(parents=True)
    (cfg.shards_dir / "gen_0150.npy").write_bytes(b"x" * 8000)
    (cfg.shards_dir / "gen_0151.npy").write_bytes(b"y" * 1000)
    count, prob = train_loop.build_replay_window(
        cfg, window_gens=4, unaugmented_since_gen=151
    )
    assert count == 2
    assert prob == pytest.approx(1.0)
    # Without legacy scaling, 9000 bytes exceeds 2000 and shrinks include_prob.
    _, raw_prob = train_loop.build_replay_window(
        cfg, window_gens=4, unaugmented_since_gen=0
    )
    assert raw_prob < 0.3

    # _run_train_net forwards --legacy-before-gen when > 0.
    seen_cmds: list[list[str]] = []

    def _fake_stream(
        cmd: list[str], env: dict[str, str], log_path: pathlib.Path
    ) -> tuple[list[str], float]:
        del env, log_path
        seen_cmds.append(cmd)
        prefix_idx = cmd.index("--save-name") + 1
        prefix = pathlib.Path(cmd[prefix_idx])
        pathlib.Path(f"{prefix}0.pt").write_bytes(b"pt")
        pathlib.Path(f"{prefix}0.pth").write_bytes(b"pth")
        return ["val epoch 0: total=1.0 policy=0.5 win=0.3 score=0.2\n"], 0.1

    monkeypatch.setattr(train_loop, "_stream_command_to_log", _fake_stream)
    train_loop._run_train_net(
        cfg=cfg,
        prefix=cfg.tmp_ckpt_dir / "g151_e",
        prev_pth=str(pth),
        epochs=1,
        lr=1e-4,
        samples_per_epoch=10,
        include_prob=1.0,
        seed=1151,
        legacy_before_gen=151,
    )
    assert "--legacy-before-gen" in seen_cmds[0]
    idx = seen_cmds[0].index("--legacy-before-gen")
    assert seen_cmds[0][idx + 1] == "151"


def test_net2net_upgrade_falls_back_on_corrupt_checkpoint(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    monkeypatch.setattr(train_loop, "CKPT_DIR", ckpt)
    bad_pth = ckpt / "t_gen0010.pth"
    bad_pth.write_bytes(b"corrupt")
    cfg = train_loop.RunConfig(
        run_dir=tmp_path / "run",
        ckpt_prefix="t",
        threads=104,
        selfplay_procs=1,
        games_scale=1.0,
        cpu_workers=1,
        max_window_bytes=10_000,
        channels=64,
        num_blocks=6,
    )
    state = {"completed_gen": 10}
    for err in (EOFError("truncated"), pickle.UnpicklingError("bad pickle")):

        def _boom(*unused_args: Any, _err: Exception = err, **kw: Any) -> None:
            del unused_args, kw
            raise _err

        monkeypatch.setattr(train_loop, "expand_checkpoint_net2net", _boom)
        assert (
            train_loop._try_net2net_upgrade(cfg, state, (48, 4), bad_pth)
            is None
        )


def test_main_max_hours_counts_warm_start_time(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    fake_bin = tmp_path / "roost"
    fake_bin.write_bytes(b"")
    monkeypatch.setattr(train_loop, "CKPT_DIR", ckpt)
    monkeypatch.setattr(train_loop, "ROOST_BIN", fake_bin)

    now = [100.0]
    monkeypatch.setattr(train_loop.time, "monotonic", lambda: now[0])

    run_dir = tmp_path / "run"
    base_state = {
        "completed_gen": 135,
        "total_games": 71132,
        "latest_pt": str(ckpt / "t_gen0135.pt"),
        "latest_pth": str(ckpt / "t_gen0135.pth"),
    }
    monkeypatch.setattr(
        train_loop, "load_state", lambda _cfg, _init, _gen: dict(base_state)
    )

    def _fake_warm_start(
        _cfg: object, state: dict[str, Any], **_kwargs: object
    ) -> dict[str, Any]:
        # Simulate warm-start consuming the full 1.0 h budget.
        now[0] += 3650.0
        state["latest_pth"] = str(ckpt / "t_gen0135_b6c64.pth")
        return state

    gens_run: list[int] = []

    def _fake_run_gen(_cfg: object, state: dict[str, Any]) -> dict[str, Any]:
        gens_run.append(int(state["completed_gen"]) + 1)
        now[0] += 2000.0
        state["completed_gen"] = int(state["completed_gen"]) + 1
        return state

    monkeypatch.setattr(train_loop, "warm_start_architecture", _fake_warm_start)
    monkeypatch.setattr(train_loop, "run_generation", _fake_run_gen)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_loop.py",
            "--run-dir",
            str(run_dir),
            "--ckpt-prefix",
            "t",
            "--max-hours",
            "1.0",
        ],
    )

    train_loop.main()

    assert gens_run == []
    saved = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    assert saved["latest_pth"].endswith("t_gen0135_b6c64.pth")

    # When warm-start takes 0.5 h of a 1.0 h budget, one gen runs and then the
    # loop stops once elapsed exceeds 1.0 h.
    now[0] = 100.0

    def _short_warm_start(
        _cfg: object, state: dict[str, Any], **_kwargs: object
    ) -> dict[str, Any]:
        now[0] += 1800.0
        return state

    monkeypatch.setattr(
        train_loop, "warm_start_architecture", _short_warm_start
    )
    monkeypatch.setattr(
        train_loop, "detect_collapse", lambda *_args, **_kwargs: None
    )

    train_loop.main()
    assert gens_run == [136]


def test_train_loop_forwards_amp_fp16_and_weight_decay_when_set(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    default_args = train_loop._parse_args(["--run-dir", str(run_dir)])
    default_cfg, _ = train_loop._build_run_config(default_args)
    assert default_cfg.amp is False
    assert default_cfg.fp16_selfplay is False
    assert default_cfg.weight_decay is None

    opt_args = train_loop._parse_args(
        [
            "--run-dir",
            str(run_dir),
            "--amp",
            "--fp16",
            "--weight-decay",
            "3e-5",
        ]
    )
    opt_cfg, _ = train_loop._build_run_config(opt_args)
    assert opt_cfg.amp is True
    assert opt_cfg.fp16_selfplay is True
    assert opt_cfg.weight_decay == pytest.approx(3e-5)

    for bad_wd in ("-1e-4", "nan"):
        bad_args = train_loop._parse_args(
            ["--run-dir", str(run_dir), f"--weight-decay={bad_wd}"]
        )
        with pytest.raises(SystemExit):
            train_loop._build_run_config(bad_args)

    train_cmds: list[list[str]] = []

    def _fake_stream(
        cmd: list[str], env: dict[str, str], log_path: pathlib.Path
    ) -> tuple[list[str], float]:
        del env, log_path
        train_cmds.append(cmd)
        prefix = pathlib.Path(cmd[cmd.index("--save-name") + 1])
        pathlib.Path(f"{prefix}0.pt").write_bytes(b"pt")
        pathlib.Path(f"{prefix}0.pth").write_bytes(b"pth")
        return ["val epoch 0: total=1.0 policy=0.5 win=0.3 score=0.2\n"], 0.1

    monkeypatch.setattr(train_loop, "_stream_command_to_log", _fake_stream)
    for cfg in (default_cfg, opt_cfg):
        train_loop._run_train_net(
            cfg=cfg,
            prefix=cfg.tmp_ckpt_dir / "g1_e",
            prev_pth=None,
            epochs=1,
            lr=1e-4,
            samples_per_epoch=1,
            include_prob=1.0,
            seed=1,
        )
    assert "--amp" not in train_cmds[0]
    assert "--weight-decay" not in train_cmds[0]
    assert "--amp" in train_cmds[1]
    wd_idx = train_cmds[1].index("--weight-decay")
    assert float(train_cmds[1][wd_idx + 1]) == pytest.approx(3e-5)

    sp_cmds: list[list[str]] = []

    class _OkProc:
        """Minimal Popen double returning exit code 0."""

        returncode = 0

        def poll(self) -> int:
            return 0

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            return 0

    def _fake_popen(cmd: list[str], **kwargs: Any) -> _OkProc:
        del kwargs
        sp_cmds.append(cmd)
        out_dir = pathlib.Path(cmd[7])
        (out_dir / "g_0.sgf").write_text(
            "(;GM[1]SZ[9];B[aa];W[]RE[B+1])\n", encoding="utf-8"
        )
        return _OkProc()

    monkeypatch.setattr(train_loop.subprocess, "Popen", _fake_popen)
    sched = train_loop.GenSchedule(1, 20, 100, 80, 40, 4, 1e-3, 1, 1)
    train_loop.harvest_selfplay(
        default_cfg, "m.pt", default_cfg.sgf_root / "g1", sched, gen=1
    )
    train_loop.harvest_selfplay(
        opt_cfg, "m.pt", opt_cfg.sgf_root / "g2", sched, gen=2
    )
    assert "--fp16" not in sp_cmds[0]
    assert "--fp16" in sp_cmds[1]


def test_train_loop_forwards_and_validates_max_grad_norm(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    default_args = train_loop._parse_args(["--run-dir", str(run_dir)])
    default_cfg, _ = train_loop._build_run_config(default_args)
    assert default_cfg.max_grad_norm is None

    opt_args = train_loop._parse_args(
        ["--run-dir", str(run_dir), "--max-grad-norm", "12.5"]
    )
    opt_cfg, _ = train_loop._build_run_config(opt_args)
    assert opt_cfg.max_grad_norm == pytest.approx(12.5)

    zero_cfg, _ = train_loop._build_run_config(
        train_loop._parse_args(
            ["--run-dir", str(run_dir), "--max-grad-norm", "0"]
        )
    )
    assert zero_cfg.max_grad_norm == pytest.approx(0.0)

    for bad_gn in ("-1.0", "nan", "inf"):
        bad_args = train_loop._parse_args(
            ["--run-dir", str(run_dir), f"--max-grad-norm={bad_gn}"]
        )
        with pytest.raises(SystemExit):
            train_loop._build_run_config(bad_args)

    train_cmds: list[list[str]] = []

    def _fake_stream(
        cmd: list[str], env: dict[str, str], log_path: pathlib.Path
    ) -> tuple[list[str], float]:
        del env, log_path
        train_cmds.append(cmd)
        prefix = pathlib.Path(cmd[cmd.index("--save-name") + 1])
        pathlib.Path(f"{prefix}0.pt").write_bytes(b"pt")
        pathlib.Path(f"{prefix}0.pth").write_bytes(b"pth")
        return ["val epoch 0: total=1.0 policy=0.5 win=0.3 score=0.2\n"], 0.1

    monkeypatch.setattr(train_loop, "_stream_command_to_log", _fake_stream)
    for cfg in (default_cfg, opt_cfg, zero_cfg):
        train_loop._run_train_net(
            cfg=cfg,
            prefix=cfg.tmp_ckpt_dir / "g1_e",
            prev_pth=None,
            epochs=1,
            lr=1e-4,
            samples_per_epoch=1,
            include_prob=1.0,
            seed=1,
        )
    assert "--max-grad-norm" not in train_cmds[0]
    gn_idx = train_cmds[1].index("--max-grad-norm")
    assert float(train_cmds[1][gn_idx + 1]) == pytest.approx(12.5)
    z_idx = train_cmds[2].index("--max-grad-norm")
    assert float(train_cmds[2][z_idx + 1]) == pytest.approx(0.0)


def test_ownership_shard_window_prune_quarantine_and_generation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    args = train_loop._parse_args(
        ["--run-dir", str(run_dir), "--with-ownership"]
    )
    cfg, _ = train_loop._build_run_config(args)
    assert cfg.with_ownership is True

    cfg.shards_dir.mkdir(parents=True)
    # Create MAX_KEPT_SHARDS + 2 primary shards plus companion .own.npy files.
    total = train_loop.MAX_KEPT_SHARDS + 2
    for gen in range(1, total + 1):
        (cfg.shards_dir / f"gen_{gen:04d}.npy").write_bytes(b"s" * 100)
        (cfg.shards_dir / f"gen_{gen:04d}.own.npy").write_bytes(b"o" * 50)

    count, _ = train_loop.build_replay_window(cfg, window_gens=3)
    assert count == 3
    assert not (cfg.shards_dir / "gen_0001.npy").exists()
    assert not (cfg.shards_dir / "gen_0001.own.npy").exists()
    assert not (cfg.shards_dir / "gen_0002.npy").exists()
    assert not (cfg.shards_dir / "gen_0002.own.npy").exists()
    win_names = sorted(p.name for p in cfg.window_dir.iterdir())
    assert win_names == [
        f"gen_{total - 2:04d}.npy",
        f"gen_{total - 2:04d}.own.npy",
        f"gen_{total - 1:04d}.npy",
        f"gen_{total - 1:04d}.own.npy",
        f"gen_{total:04d}.npy",
        f"gen_{total:04d}.own.npy",
    ]

    moved = train_loop.quarantine_collapsed_shards(cfg, first_bad_gen=total - 1)
    assert moved == 2
    q_names = sorted(p.name for p in (cfg.shards_dir / "quarantined").iterdir())
    assert q_names == [
        f"gen_{total - 1:04d}.npy",
        f"gen_{total - 1:04d}.own.npy",
        f"gen_{total:04d}.npy",
        f"gen_{total:04d}.own.npy",
    ]

    seen_cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> None:
        del kwargs
        seen_cmds.append(cmd)
        out_tmp = pathlib.Path(cmd[4])
        out_tmp.write_bytes(b"shard")
        if "--with-ownership" in cmd:
            train_loop._own_path_for(out_tmp).write_bytes(b"own")

    monkeypatch.setattr(train_loop.subprocess, "run", _fake_run)
    monkeypatch.setattr(
        train_loop,
        "_audit_shard",
        lambda _p: {
            "b_win_rate": 0.5,
            "b_win_pos_offb": 0.5,
            "b_win_neg_offb": 0.5,
            "mean_pass_p": 0.01,
            "mean_coupon_p": 0.1,
            "mean_score_norm": 0.0,
        },
    )
    sched = train_loop.GenSchedule(1, 20, 100, 80, 40, 4, 1e-3, 1, 1)
    sgf_dir = cfg.sgf_root / "gen_0030"
    sgf_dir.mkdir(parents=True)
    shard_path, _, _ = train_loop._shard_generation_sgfs(
        cfg, 30, sgf_dir, sched, n_games=1
    )
    assert "--with-ownership" in seen_cmds[0]
    assert shard_path.exists()
    assert (cfg.shards_dir / "gen_0030.own.npy").read_bytes() == b"own"


def test_shard_generation_sgfs_unlinks_stale_ownership_before_replace(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run_stale"
    sched = train_loop.GenSchedule(1, 20, 100, 80, 40, 4, 1e-3, 1, 1)
    monkeypatch.setattr(
        train_loop,
        "_audit_shard",
        lambda _p: {
            "b_win_rate": 0.5,
            "b_win_pos_offb": 0.5,
            "b_win_neg_offb": 0.5,
            "mean_pass_p": 0.01,
            "mean_coupon_p": 0.1,
            "mean_score_norm": 0.0,
        },
    )

    def _fake_run(cmd: list[str], **kwargs: Any) -> None:
        del kwargs
        out_tmp = pathlib.Path(cmd[4])
        out_tmp.write_bytes(b"new-shard")
        if "--with-ownership" in cmd:
            train_loop._own_path_for(out_tmp).write_bytes(b"new-own")

    monkeypatch.setattr(train_loop.subprocess, "run", _fake_run)

    # Resharding without --with-ownership removes stale gen_0030.own.npy.
    plain_cfg = _cfg(run_dir)
    plain_cfg.shards_dir.mkdir(parents=True)
    stale_own = plain_cfg.shards_dir / "gen_0030.own.npy"
    (plain_cfg.shards_dir / "gen_0030.npy").write_bytes(b"old-shard")
    stale_own.write_bytes(b"stale-own")
    sgf_dir = plain_cfg.sgf_root / "gen_0030"
    sgf_dir.mkdir(parents=True)
    train_loop._shard_generation_sgfs(plain_cfg, 30, sgf_dir, sched, n_games=1)
    assert (plain_cfg.shards_dir / "gen_0030.npy").read_bytes() == b"new-shard"
    assert not stale_own.exists()

    # Resharding with --with-ownership unlinks old .own.npy before replacing.
    own_cfg = train_loop.RunConfig(
        run_dir=run_dir,
        ckpt_prefix="t",
        threads=104,
        selfplay_procs=1,
        games_scale=1.0,
        cpu_workers=1,
        max_window_bytes=1,
        with_ownership=True,
    )
    stale_own2 = own_cfg.shards_dir / "gen_0031.own.npy"
    (own_cfg.shards_dir / "gen_0031.npy").write_bytes(b"old-shard")
    stale_own2.write_bytes(b"stale-own")
    sgf_dir2 = own_cfg.sgf_root / "gen_0031"
    sgf_dir2.mkdir(parents=True)
    real_replace = os.replace
    own_existed_at_shard_replace: list[bool] = []

    def _spy_replace(src: Any, dst: Any) -> None:
        if pathlib.Path(dst).name == "gen_0031.npy":
            own_existed_at_shard_replace.append(stale_own2.exists())
        real_replace(src, dst)

    monkeypatch.setattr(train_loop.os, "replace", _spy_replace)
    train_loop._shard_generation_sgfs(own_cfg, 31, sgf_dir2, sched, n_games=1)
    assert own_existed_at_shard_replace == [False]
    assert stale_own2.read_bytes() == b"new-own"


def test_own_path_naming_in_sync() -> None:
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    ks_spec = importlib.util.spec_from_file_location(
        "kaggle_session_sync_check",
        repo_root / "tools" / "kaggle_session.py",
    )
    assert ks_spec is not None and ks_spec.loader is not None
    ks_mod = importlib.util.module_from_spec(ks_spec)
    ks_spec.loader.exec_module(ks_mod)

    samples = (
        pathlib.Path("gen_0001.npy"),
        pathlib.Path("/tmp/gen_0001.npy.tmp"),
        pathlib.Path("custom_shard"),
    )
    for sample in samples:
        expected = generate_data.ownership_path_for(sample)
        assert train_loop._own_path_for(sample) == expected
        assert ks_mod._own_path_for(sample) == expected


def test_arch_cli_default_and_v1_ownership_warning(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_dir = tmp_path / "run"
    fresh_cfg, _ = train_loop._build_run_config(
        train_loop._parse_args(["--run-dir", str(run_dir)])
    )
    assert fresh_cfg.arch == "v1"

    # Combining --with-ownership with v1 logs a clear warning; v2 does not.
    capsys.readouterr()
    train_loop._build_run_config(
        train_loop._parse_args(["--run-dir", str(run_dir), "--with-ownership"])
    )
    warn_v1 = capsys.readouterr().out
    assert "v1 ignores ownership targets" in warn_v1

    train_loop._build_run_config(
        train_loop._parse_args(
            ["--run-dir", str(run_dir), "--arch", "v2", "--with-ownership"]
        )
    )
    assert "ignores ownership targets" not in capsys.readouterr().out


def test_arch_cli_resume_v1_to_v2_warm_start_and_downgrade_guard(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    monkeypatch.setattr(train_loop, "CKPT_DIR", ckpt)
    run_dir = tmp_path / "run"

    # Legacy state.json without "arch" defaults to "v1" on load and resume.
    run_dir.mkdir(parents=True)
    old_pt = ckpt / "t_gen0135_b6c64.pt"
    old_pth = ckpt / "t_gen0135_b6c64.pth"
    old_pt.write_bytes(b"v1-pt")
    old_pth.write_bytes(b"v1-pth")
    (run_dir / "state.json").write_text(
        json.dumps(
            {
                "completed_gen": 135,
                "total_games": 5000,
                "latest_pt": str(old_pt),
                "latest_pth": str(old_pth),
                "channels": 64,
                "num_blocks": 6,
            }
        ),
        encoding="utf-8",
    )
    resumed_cfg, _ = train_loop._build_run_config(
        train_loop._parse_args(
            ["--run-dir", str(run_dir), "--ckpt-prefix", "t"]
        )
    )
    assert (resumed_cfg.arch, resumed_cfg.channels, resumed_cfg.num_blocks) == (
        "v1",
        64,
        6,
    )
    resumed_state = train_loop.load_state(resumed_cfg, None, 0)
    assert resumed_state["arch"] == "v1"

    # Switching v1 6x64 -> v2 6x64 skips Net2Net and runs shard warm-start.
    (run_dir / "shards").mkdir(parents=True)
    (run_dir / "shards" / "gen_0135.npy").write_bytes(b"shard")
    v2_cfg, _ = train_loop._build_run_config(
        train_loop._parse_args(
            ["--run-dir", str(run_dir), "--ckpt-prefix", "t", "--arch", "v2"]
        )
    )
    assert (v2_cfg.arch, v2_cfg.channels, v2_cfg.num_blocks) == ("v2", 64, 6)

    def _forbid_net2net(*unused_args: Any, **unused_kw: Any) -> Any:
        del unused_args, unused_kw
        raise AssertionError("Net2Net must be skipped when arch changes")

    monkeypatch.setattr(train_loop, "_try_net2net_upgrade", _forbid_net2net)
    seen_cmds: list[list[str]] = []

    def _fake_stream(
        cmd: list[str], env: dict[str, str], log_path: pathlib.Path
    ) -> tuple[list[str], float]:
        del env, log_path
        seen_cmds.append(cmd)
        prefix = pathlib.Path(cmd[cmd.index("--save-name") + 1])
        pathlib.Path(f"{prefix}0.pt").write_bytes(b"v2-pt")
        pathlib.Path(f"{prefix}0.pth").write_bytes(b"v2-pth")
        return ["val epoch 0: total=1.0 policy=0.5 win=0.3 score=0.2\n"], 0.1

    monkeypatch.setattr(train_loop, "_stream_command_to_log", _fake_stream)
    upgraded = train_loop.warm_start_architecture(
        v2_cfg, resumed_state, epochs=1, lr=1e-3, samples_per_epoch=1
    )
    assert "--arch" in seen_cmds[0]
    assert seen_cmds[0][seen_cmds[0].index("--arch") + 1] == "v2"
    assert upgraded["arch"] == "v2"
    assert pathlib.Path(upgraded["latest_pth"]).name == "t_gen0135_v2_b6c64.pth"
    assert old_pth.read_bytes() == b"v1-pth"

    # Resuming v2 state without --arch inherits "v2"; v2 -> v1 is a downgrade.
    train_loop.save_state(v2_cfg, upgraded)
    inherited_v2, _ = train_loop._build_run_config(
        train_loop._parse_args(["--run-dir", str(run_dir)])
    )
    assert inherited_v2.arch == "v2"
    with pytest.raises(RuntimeError, match="downgrade"):
        train_loop.warm_start_architecture(resumed_cfg, dict(upgraded))

    # Collapse quarantine moves v2 upgrade anchors too.
    moved = train_loop.quarantine_collapsed_checkpoints(v2_cfg, 136)
    assert moved >= 2
    assert (ckpt / "quarantined" / "t_gen0135_v2_b6c64.pth").exists()


def test_load_state_rejects_seed_arch_mismatch(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    monkeypatch.setattr(train_loop, "CKPT_DIR", ckpt)
    seed_pth = ckpt / "t_gen0000.pth"
    seed_pth.write_bytes(b"v1-seed")
    monkeypatch.setattr(
        train_loop, "checkpoint_arch_spec", lambda _p: ("v1", 48, 4)
    )

    run_dir = tmp_path / "fresh_v2"
    v2_cfg, _ = train_loop._build_run_config(
        train_loop._parse_args(
            ["--run-dir", str(run_dir), "--ckpt-prefix", "t", "--arch", "v2"]
        )
    )
    with pytest.raises(
        ValueError,
        match=r"architecture 'v1'.*--arch 'v2'.*Move the seed.*--arch v1",
    ):
        train_loop.load_state(v2_cfg, init_pth=None, init_gen=0)

    for extra_flag in (["--channels", "64"], ["--num-blocks", "6"]):
        bad_cfg, _ = train_loop._build_run_config(
            train_loop._parse_args(
                ["--run-dir", str(run_dir), "--ckpt-prefix", "t", *extra_flag]
            )
        )
        with pytest.raises(
            ValueError,
            match=r"--arch v1 --channels 48 --num-blocks 4",
        ):
            train_loop.load_state(bad_cfg, init_pth=None, init_gen=0)


def test_export_seed_checkpoint_rejects_shape_mismatch(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_torch: Any = types.ModuleType("torch")
    fake_torch.load = lambda *_a, **_kw: {"w": 1}
    fake_net: Any = types.ModuleType("net")
    fake_net.infer_arch_spec = lambda _sd: ("v1", 48, 4)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "net", fake_net)

    for arch, channels, num_blocks in (
        ("v2", 48, 4),
        ("v1", 64, 4),
        ("v1", 48, 6),
    ):
        with pytest.raises(
            ValueError,
            match=r"--arch v1 --channels 48 --num-blocks 4",
        ):
            train_loop.export_seed_checkpoint(
                tmp_path / "init.pth",
                tmp_path / "out.pth",
                tmp_path / "out.pt",
                channels=channels,
                num_blocks=num_blocks,
                arch=arch,
            )


def test_valid_arches_in_sync() -> None:
    assert train_loop.VALID_ARCHES == train_net.VALID_ARCHES
    net_mod = pytest.importorskip("net")
    assert train_loop.VALID_ARCHES == net_mod.VALID_ARCHES


def test_atomic_copy_removes_temp_file_on_failure(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Fails without cleanup because interrupted copies leave a .tmp file.
    src = tmp_path / "src.pt"
    dst = tmp_path / "dst.pt"
    tmp_file = tmp_path / "dst.pt.tmp"
    src.write_bytes(b"weights")

    def _fail_copy(from_path: Any, to_path: Any) -> None:
        del from_path
        pathlib.Path(to_path).write_bytes(b"part")
        raise SystemExit(143)

    monkeypatch.setattr(train_loop.shutil, "copy2", _fail_copy)
    with pytest.raises(SystemExit):
        train_loop._atomic_copy(src, dst)
    assert not tmp_file.exists()
    assert not dst.exists()

    monkeypatch.undo()

    def _fail_replace(from_path: Any, to_path: Any) -> None:
        del from_path, to_path
        raise OSError("replace failed")

    monkeypatch.setattr(train_loop.os, "replace", _fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        train_loop._atomic_copy(src, dst)
    assert not tmp_file.exists()
    assert not dst.exists()


def test_load_state_removes_seed_temp_on_export_failure(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Fails without finally cleanup because export errors leave .pth.seed.
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    monkeypatch.setattr(train_loop, "CKPT_DIR", ckpt)
    init_pth = tmp_path / "init.pth"
    init_pth.write_bytes(b"seed")
    seed_tmp = ckpt / "t_gen0000.pth.seed"
    monkeypatch.setattr(train_loop, "checkpoint_arch_spec", lambda _p: None)

    def _fail_export(tmp_pth: pathlib.Path, *_args: Any, **_kw: Any) -> None:
        assert tmp_pth == seed_tmp
        assert seed_tmp.exists()
        raise RuntimeError("export failed")

    monkeypatch.setattr(train_loop, "export_seed_checkpoint", _fail_export)
    with pytest.raises(RuntimeError, match="export failed"):
        train_loop.load_state(_cfg(tmp_path / "run"), init_pth, init_gen=0)
    assert not seed_tmp.exists()


def test_build_replay_window_unlinks_ownership_before_stale_shard(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Fails without swapping unlink order because stale .npy unlinks first.
    cfg = _cfg(tmp_path / "run")
    cfg.shards_dir.mkdir(parents=True)
    total = train_loop.MAX_KEPT_SHARDS + 1
    for gen in range(1, total + 1):
        (cfg.shards_dir / f"gen_{gen:04d}.npy").write_bytes(b"shard")
    (cfg.shards_dir / "gen_0001.own.npy").write_bytes(b"own")

    real_unlink = pathlib.Path.unlink
    unlinked: list[str] = []

    def _spy_unlink(self: pathlib.Path, missing_ok: bool = False) -> None:
        if self.parent == cfg.shards_dir:
            unlinked.append(self.name)
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(pathlib.Path, "unlink", _spy_unlink)
    train_loop.build_replay_window(cfg, window_gens=4)
    assert unlinked == ["gen_0001.own.npy", "gen_0001.npy"]


def test_export_seed_checkpoint_writes_pth_atomically(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Fails when export_seed_checkpoint writes directly to out_pth.
    out_pth = tmp_path / "seed.pth"
    out_pt = tmp_path / "seed.pt"
    out_pth.write_bytes(b"old-pth")
    saved_targets: list[pathlib.Path] = []
    old_intact_during_save: list[bool] = []

    class _FakeModel:
        """Minimal model double for seed checkpoint export."""

        def load_state_dict(self, _sd: object) -> None:
            pass

        def eval(self) -> None:
            pass

        def state_dict(self) -> dict[str, int]:
            return {"w": 1}

    class _FakeScripted:
        """Minimal TorchScript double for seed checkpoint export."""

        def save(self, path: str) -> None:
            pathlib.Path(path).write_bytes(b"new-pt")

    def _fake_save(_obj: object, target: pathlib.Path) -> None:
        saved_targets.append(pathlib.Path(target))
        old_intact_during_save.append(out_pth.read_bytes() == b"old-pth")
        pathlib.Path(target).write_bytes(b"new-pth")

    fake_torch: Any = types.ModuleType("torch")
    fake_torch.load = lambda *_a, **_kw: {"w": 1}
    fake_torch.save = _fake_save
    fake_torch.jit = types.SimpleNamespace(script=lambda _m: _FakeScripted())
    fake_net: Any = types.ModuleType("net")
    fake_net.infer_arch_spec = lambda _sd: ("v1", 8, 2)
    fake_net.build_net = lambda *_a: _FakeModel()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "net", fake_net)

    train_loop.export_seed_checkpoint(
        tmp_path / "init.pth", out_pth, out_pt, channels=8, num_blocks=2
    )
    assert saved_targets == [tmp_path / "seed.pth.tmp"]
    assert old_intact_during_save == [True]
    assert out_pth.read_bytes() == b"new-pth"
    assert out_pt.read_bytes() == b"new-pt"


def test_save_checkpoint_pair_cleans_temp_files_on_failure(
    tmp_path: pathlib.Path,
) -> None:
    out_pth = tmp_path / "ckpt.pth"
    out_pt = tmp_path / "ckpt.pt"
    out_pth.write_bytes(b"old-pth")
    out_pt.write_bytes(b"old-pt")

    class _Model:
        def state_dict(self) -> dict[str, int]:
            return {"w": 1}

    class _FailScripted:
        def save(self, path: str) -> None:
            pathlib.Path(path).write_bytes(b"partial-pt")
            raise RuntimeError("script save failed")

    def _write_pth(_obj: object, target: pathlib.Path) -> None:
        pathlib.Path(target).write_bytes(b"partial-pth")

    fake_torch: Any = types.SimpleNamespace(
        save=_write_pth,
        jit=types.SimpleNamespace(script=lambda _m: _FailScripted()),
    )
    with pytest.raises(RuntimeError, match="script save failed"):
        train_loop._save_checkpoint_pair(fake_torch, _Model(), out_pth, out_pt)
    assert out_pth.read_bytes() == b"old-pth"
    assert out_pt.read_bytes() == b"old-pt"
    assert list(tmp_path.glob("*.tmp")) == []


def test_build_replay_window_sorts_shards_by_integer_generation(
    tmp_path: pathlib.Path,
) -> None:
    cfg = _cfg(tmp_path / "run")
    cfg.shards_dir.mkdir(parents=True)
    for name in ("gen_9999.npy", "gen_09999.npy", "gen_10000.npy"):
        (cfg.shards_dir / name).write_bytes(b"s")

    count, _ = train_loop.build_replay_window(cfg, window_gens=1)
    assert count == 1
    assert [p.name for p in cfg.window_dir.iterdir()] == ["gen_10000.npy"]


def test_wait_for_selfplay_caches_complete_sgfs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sgf_dir = tmp_path / "sgf" / "p0"
    sgf_dir.mkdir(parents=True)
    done_sgf = sgf_dir / "g0.sgf"
    done_sgf.write_text("(;GM[1]SZ[9];B[aa];W[]RE[B+1])\n", encoding="utf-8")
    part_sgf = sgf_dir / "g1.sgf"
    part_sgf.write_text("(;GM[1]SZ[9]", encoding="utf-8")

    checked: list[str] = []
    real_check = train_loop._is_complete_sgf

    def _spy_check(path: pathlib.Path) -> bool:
        checked.append(path.name)
        return real_check(path)

    polls = [0]

    class _Proc:
        returncode = 0

        def poll(self) -> int | None:
            polls[0] += 1
            if polls[0] == 3:
                part_sgf.write_text(
                    "(;GM[1]SZ[9];B[bb];W[]RE[B+1])\n", encoding="utf-8"
                )
            return 0 if polls[0] >= 5 else None

    monkeypatch.setattr(train_loop, "_is_complete_sgf", _spy_check)
    monkeypatch.setattr(train_loop.time, "sleep", lambda _s: None)
    proc: Any = _Proc()
    train_loop._wait_for_selfplay(
        [proc], [tmp_path / "p0.log"], tmp_path / "sgf", 2, 0.0
    )
    assert checked.count("g0.sgf") == 1
    assert checked.count("g1.sgf") == 2
