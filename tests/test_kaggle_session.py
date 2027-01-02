"""Unit tests for tools/kaggle_session.py restore safety and exit codes."""

import io
import json
import pathlib
import sys
import tarfile
import types
from typing import Any

import pytest

from tests import helpers

kaggle_session: Any = helpers.load_tool_module("kaggle_session")


def _add_bytes(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def _write_valid_tarball(path: pathlib.Path, gen: int = 135) -> None:
    state = {
        "completed_gen": gen,
        "total_games": 5000,
        "latest_pt": f"checkpoints/gpu_gen{gen:04d}_b6c64.pt",
        "latest_pth": f"checkpoints/gpu_gen{gen:04d}_b6c64.pth",
    }
    with tarfile.open(path, "w:gz") as tar:
        _add_bytes(tar, "runs/gpu/state.json", json.dumps(state).encode())
        _add_bytes(tar, "runs/gpu/metrics.jsonl", b'{"gen": 135}\n')
        _add_bytes(tar, "runs/gpu/train.log", b"log line\n")
        _add_bytes(tar, f"runs/gpu/shards/gen_{gen:04d}.npy", b"shard")
        _add_bytes(
            tar, f"checkpoints/gpu_gen{gen:04d}_b6c64.pth", b"safe-weights"
        )
        _add_bytes(tar, f"checkpoints/gpu_gen{gen:04d}_b6c64.pt", b"untrusted")


def test_restore_valid_tarball_and_reexports_paired_pt(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(kaggle_session, "REPO_ROOT", repo)
    monkeypatch.setattr(kaggle_session, "CKPT_DIR", repo / "checkpoints")

    input_root = tmp_path / "input"
    tb_dir = input_root / "prev-run"
    tb_dir.mkdir(parents=True)
    _write_valid_tarball(tb_dir / kaggle_session.STATE_TARBALL, gen=135)

    reexported: list[tuple[str, str]] = []

    def _fake_reexport(pth_path: pathlib.Path, pt_path: pathlib.Path) -> None:
        assert pth_path.read_bytes() == b"safe-weights"
        assert not pt_path.exists()
        pt_path.write_bytes(b"reexported-pt")
        reexported.append((pth_path.name, pt_path.name))

    run_dir = repo / "runs" / "gpu"
    ok = kaggle_session.restore(input_root, run_dir, reexport_fn=_fake_reexport)
    assert ok is True
    assert (run_dir / "state.json").exists()
    assert (run_dir / "metrics.jsonl").exists()
    assert (run_dir / "train.log").exists()
    assert (run_dir / "shards" / "gen_0135.npy").read_bytes() == b"shard"
    pt_out = repo / "checkpoints" / "gpu_gen0135_b6c64.pt"
    assert pt_out.read_bytes() == b"reexported-pt"
    assert reexported == [("gpu_gen0135_b6c64.pth", "gpu_gen0135_b6c64.pt")]


@pytest.mark.parametrize(
    "bad_name",
    [
        "../outside.txt",
        "/etc/passwd",
        "train_net.py",
        "tools/train_loop.py",
        "checkpoints/sub/gpu_gen0001.pth",
        "runs/gpu/shards/evil.py",
    ],
)
def test_restore_rejects_disallowed_paths(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_name: str,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(kaggle_session, "REPO_ROOT", repo)
    monkeypatch.setattr(kaggle_session, "CKPT_DIR", repo / "checkpoints")

    tb = tmp_path / kaggle_session.STATE_TARBALL
    with tarfile.open(tb, "w:gz") as tar:
        _add_bytes(tar, "runs/gpu/state.json", b'{"completed_gen": 1}')
        _add_bytes(tar, bad_name, b"payload")

    with pytest.raises(ValueError, match="tarball member"):
        kaggle_session.restore(
            tmp_path, repo / "runs" / "gpu", state_path=tb, reexport_pt=False
        )
    assert not (repo / "train_net.py").exists()


def test_restore_rejects_symlinks_and_hardlinks(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(kaggle_session, "REPO_ROOT", repo)
    monkeypatch.setattr(kaggle_session, "CKPT_DIR", repo / "checkpoints")

    for link_type in (tarfile.SYMTYPE, tarfile.LNKTYPE):
        tb = tmp_path / f"bad_{int.from_bytes(link_type, 'big')}.tar.gz"
        with tarfile.open(tb, "w:gz") as tar:
            info = tarfile.TarInfo("runs/gpu/state.json")
            info.type = link_type
            info.linkname = "/etc/passwd"
            tar.addfile(info)
        assert kaggle_session._tarball_gen(tb, repo / "runs" / "gpu") == -1
        with pytest.raises(ValueError, match="non-regular"):
            kaggle_session.restore(
                tmp_path,
                repo / "runs" / "gpu",
                state_path=tb,
                reexport_pt=False,
            )


def test_restore_state_path_override_ignores_input_root(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(kaggle_session, "REPO_ROOT", repo)
    monkeypatch.setattr(kaggle_session, "CKPT_DIR", repo / "checkpoints")

    input_root = tmp_path / "input"
    (input_root / "other").mkdir(parents=True)
    _write_valid_tarball(
        input_root / "other" / kaggle_session.STATE_TARBALL, gen=999
    )
    explicit = tmp_path / "mine.tar.gz"
    _write_valid_tarball(explicit, gen=42)

    run_dir = repo / "runs" / "gpu"
    ok = kaggle_session.restore(
        input_root, run_dir, state_path=explicit, reexport_pt=False
    )
    assert ok is True
    state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    assert state["completed_gen"] == 42


@pytest.mark.parametrize(
    ("train_result", "expected_exit"),
    [
        ((0, False), None),
        ((-15, True), None),
        ((3, False), 3),
        ((1, False), 1),
        ((-6, False), 1),
    ],
)
def test_main_exit_codes_and_always_packages(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    train_result: tuple[int, bool],
    expected_exit: int | None,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(kaggle_session, "REPO_ROOT", repo)
    monkeypatch.setattr(kaggle_session, "CKPT_DIR", repo / "checkpoints")

    packaged: list[pathlib.Path] = []
    monkeypatch.setattr(
        kaggle_session, "restore", lambda *unused_a, **unused_kw: False
    )
    monkeypatch.setattr(
        kaggle_session, "train", lambda *unused_a, **unused_kw: train_result
    )

    def _fake_package(
        run_dir: pathlib.Path,
        prefix: str,
        out_dir: pathlib.Path,
        keep_shards: int = kaggle_session.KEEP_SHARDS,
    ) -> None:
        del run_dir, prefix, keep_shards
        packaged.append(out_dir)

    monkeypatch.setattr(kaggle_session, "package", _fake_package)
    out_dir = tmp_path / "out"
    argv: list[str] = [
        "--input-root",
        str(tmp_path / "in"),
        "--output-dir",
        str(out_dir),
    ]
    if expected_exit is None:
        kaggle_session.main(argv)
    else:
        with pytest.raises(SystemExit) as exc_info:
            kaggle_session.main(argv)
        assert exc_info.value.code == expected_exit
    assert packaged == [out_dir]


def _write_live_state(
    repo: pathlib.Path,
    run_dir: pathlib.Path,
    prefix: str,
    gen: int,
    suffix: str = "",
) -> dict[str, object]:
    ckpt_dir = repo / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "shards").mkdir(parents=True, exist_ok=True)
    stem = f"{prefix}_gen{gen:04d}{suffix}"
    pt = ckpt_dir / f"{stem}.pt"
    pth = ckpt_dir / f"{stem}.pth"
    pt.write_bytes(f"pt-{gen}{suffix}".encode())
    pth.write_bytes(f"pth-{gen}{suffix}".encode())
    (run_dir / "shards" / f"gen_{gen:04d}.npy").write_bytes(b"shard")
    state: dict[str, object] = {
        "completed_gen": gen,
        "total_games": gen * 100,
        "latest_pt": str(pt),
        "latest_pth": str(pth),
    }
    (run_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")
    return state


def test_remaining_budget_subtracts_elapsed_and_guards_zero() -> None:
    assert kaggle_session._remaining_budget(0.0, 2.0) == 0.0
    assert kaggle_session._remaining_budget(6.0, 0.5) == pytest.approx(5.5)
    assert kaggle_session._remaining_budget(6.0, 6.0) is None
    assert kaggle_session._remaining_budget(6.0, 6.5) is None
    assert kaggle_session._remaining_budget(1.0, 1.0 - 1e-8) is None


def test_periodic_checkpoint_mirrors_each_gen_and_packages_on_interval(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    run_dir = repo / "runs" / "gpu"
    out_dir = tmp_path / "out"
    monkeypatch.setattr(kaggle_session, "REPO_ROOT", repo)
    monkeypatch.setattr(kaggle_session, "CKPT_DIR", repo / "checkpoints")

    now = [1000.0]
    monkeypatch.setattr(kaggle_session.time, "monotonic", lambda: now[0])

    _write_live_state(repo, run_dir, "gpu", gen=1)
    last_sig, last_t = kaggle_session._maybe_checkpoint_line(
        line="[2026-12-25] Gen 0001 COMPLETE | total_games=100",
        run_dir=run_dir,
        prefix="gpu",
        out_dir=out_dir,
        initial_sig=None,
        last_packaged_sig=None,
        last_package_time=900.0,
        package_interval_mins=45.0,
    )
    assert last_sig is None
    assert last_t == 900.0
    assert (out_dir / "gpu_latest.pt").read_bytes() == b"pt-1"
    assert (out_dir / "gpu_latest.pth").read_bytes() == b"pth-1"
    assert not (out_dir / kaggle_session.STATE_TARBALL).exists()

    _write_live_state(repo, run_dir, "gpu", gen=2)
    now[0] = 900.0 + 46.0 * 60.0
    last_sig, last_t = kaggle_session._maybe_checkpoint_line(
        line="[2026-12-25] Gen 0002 COMPLETE | total_games=200",
        run_dir=run_dir,
        prefix="gpu",
        out_dir=out_dir,
        initial_sig=None,
        last_packaged_sig=last_sig,
        last_package_time=last_t,
        package_interval_mins=45.0,
    )
    assert last_sig is not None
    assert last_sig[0] == 2
    assert last_t == now[0]
    tarball = out_dir / kaggle_session.STATE_TARBALL
    assert tarball.exists()
    assert kaggle_session._tarball_gen(tarball, run_dir) == 2
    assert (out_dir / "gpu_latest.pt").read_bytes() == b"pt-2"
    assert list(out_dir.glob("*.tmp")) == []


def test_warm_start_trainer_start_triggers_immediate_package(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    run_dir = repo / "runs" / "gpu"
    out_dir = tmp_path / "out"
    monkeypatch.setattr(kaggle_session, "REPO_ROOT", repo)
    monkeypatch.setattr(kaggle_session, "CKPT_DIR", repo / "checkpoints")

    _write_live_state(repo, run_dir, "gpu", gen=135)
    initial_sig = kaggle_session._state_signature(run_dir)
    assert initial_sig is not None

    sig, _ = kaggle_session._maybe_checkpoint_line(
        line="[2026-12-25] Starting trainer at gen 135 (4x48)",
        run_dir=run_dir,
        prefix="gpu",
        out_dir=out_dir,
        initial_sig=initial_sig,
        last_packaged_sig=None,
        last_package_time=0.0,
        package_interval_mins=45.0,
    )
    assert sig is None
    assert not (out_dir / kaggle_session.STATE_TARBALL).exists()

    _write_live_state(repo, run_dir, "gpu", gen=135, suffix="_v2_b6c64")
    sig, _ = kaggle_session._maybe_checkpoint_line(
        line="[2026-12-25] Starting trainer at gen 135 (6x64)",
        run_dir=run_dir,
        prefix="gpu",
        out_dir=out_dir,
        initial_sig=initial_sig,
        last_packaged_sig=None,
        last_package_time=0.0,
        package_interval_mins=45.0,
    )
    assert sig is not None
    assert sig[1].endswith("gpu_gen0135_v2_b6c64.pth")
    tarball = out_dir / kaggle_session.STATE_TARBALL
    assert tarball.exists()
    assert (out_dir / "gpu_latest.pth").read_bytes() == b"pth-135_v2_b6c64"
    with tarfile.open(tarball, "r:gz") as tf:
        names = set(tf.getnames())
    assert "checkpoints/gpu_gen0135_v2_b6c64.pth" in names
    assert "checkpoints/gpu_gen0135_v2_b6c64.pt" in names


def test_main_subtracts_restore_time_and_skips_if_exhausted(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    run_dir = repo / "runs" / "gpu"
    out_dir = tmp_path / "out"
    monkeypatch.setattr(kaggle_session, "REPO_ROOT", repo)
    monkeypatch.setattr(kaggle_session, "CKPT_DIR", repo / "checkpoints")
    _write_live_state(repo, run_dir, "gpu", gen=5)

    now = [100.0]
    monkeypatch.setattr(kaggle_session.time, "monotonic", lambda: now[0])

    def _slow_restore(
        _in: pathlib.Path, _run: pathlib.Path, **_kw: object
    ) -> bool:
        now[0] += 1800.0
        return True

    recorded: list[tuple[float, float]] = []

    def _fake_train(
        _run: pathlib.Path,
        _prefix: str,
        hours: float,
        hard_hours: float,
        _extra: list[str],
        **_kw: object,
    ) -> tuple[int, bool]:
        recorded.append((hours, hard_hours))
        return 0, False

    monkeypatch.setattr(kaggle_session, "restore", _slow_restore)
    monkeypatch.setattr(kaggle_session, "train", _fake_train)

    kaggle_session.main(
        [
            "--input-root",
            str(tmp_path / "in"),
            "--output-dir",
            str(out_dir),
            "--run-dir",
            str(run_dir),
            "--hours",
            "6.0",
            "--hard-hours",
            "6.5",
        ]
    )
    assert recorded == [(pytest.approx(5.5), pytest.approx(6.0))]
    assert (out_dir / kaggle_session.STATE_TARBALL).exists()

    recorded.clear()
    kaggle_session.main(
        [
            "--input-root",
            str(tmp_path / "in"),
            "--output-dir",
            str(out_dir),
            "--run-dir",
            str(run_dir),
            "--hours",
            "0.25",
            "--hard-hours",
            "0.5",
        ]
    )
    assert recorded == []


def test_sigterm_stops_trainer_and_packages_completed_state(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os  # noqa: PLC0415
    import signal  # noqa: PLC0415
    import subprocess  # noqa: PLC0415
    import time  # noqa: PLC0415

    repo = tmp_path / "repo"
    tools_dir = repo / "tools"
    tools_dir.mkdir(parents=True)
    monkeypatch.setattr(kaggle_session, "REPO_ROOT", repo)
    out_dir = tmp_path / "out"
    child_pid_file = tmp_path / "child.pid"

    fake_trainer = tools_dir / "train_loop.py"
    fake_trainer.write_text(
        "\n".join(
            [
                "import json, os, pathlib, time",
                f"repo = pathlib.Path({str(repo)!r})",
                "run_dir = repo / 'runs' / 'gpu'",
                "ckpt_dir = repo / 'checkpoints'",
                "run_dir.mkdir(parents=True, exist_ok=True)",
                "(run_dir / 'shards').mkdir(parents=True, exist_ok=True)",
                "ckpt_dir.mkdir(parents=True, exist_ok=True)",
                f"pathlib.Path({str(child_pid_file)!r}).write_text("
                "str(os.getpid()), encoding='utf-8')",
                "pt = ckpt_dir / 'gpu_gen0001.pt'",
                "pth = ckpt_dir / 'gpu_gen0001.pth'",
                "pt.write_bytes(b'pt-gen1')",
                "pth.write_bytes(b'pth-gen1')",
                "(run_dir / 'shards' / 'gen_0001.npy').write_bytes(b'sh1')",
                "state = {'completed_gen': 1, 'total_games': 50, "
                "'latest_pt': str(pt), 'latest_pth': str(pth)}",
                "(run_dir / 'state.json').write_text("
                "json.dumps(state), encoding='utf-8')",
                "print('Gen 0001 COMPLETE | total_games=50', flush=True)",
                "print('READY_FOR_SIGTERM', flush=True)",
                "time.sleep(30)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    session_src = (
        pathlib.Path(__file__).resolve().parents[1]
        / "tools"
        / "kaggle_session.py"
    )
    in_dir = tmp_path / "in"
    runner = "\n".join(
        [
            "import importlib.util, pathlib",
            "spec = importlib.util.spec_from_file_location(",
            f"    'ks', {str(session_src)!r}",
            ")",
            "mod = importlib.util.module_from_spec(spec)",
            "spec.loader.exec_module(mod)",
            f"mod.REPO_ROOT = pathlib.Path({str(repo)!r})",
            "mod.CKPT_DIR = mod.REPO_ROOT / 'checkpoints'",
            "mod.main([",
            f"    '--input-root', {str(in_dir)!r},",
            f"    '--output-dir', {str(out_dir)!r},",
            "    '--hours', '1.0',",
            "    '--hard-hours', '2.0',",
            "    '--package-interval-mins', '60',",
            "])",
        ]
    )
    proc = subprocess.Popen(
        [sys.executable, "-u", "-c", runner],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert proc.stdout is not None
    lines: list[str] = []
    ready = False
    deadline = time.monotonic() + 10.0
    for line in proc.stdout:
        lines.append(line)
        if "READY_FOR_SIGTERM" in line:
            ready = True
            os.kill(proc.pid, signal.SIGTERM)
            break
        if time.monotonic() > deadline:
            proc.kill()
            break

    rest, _ = proc.communicate(timeout=10.0)
    lines.append(rest)
    assert ready, "Fake trainer did not reach READY_FOR_SIGTERM:\n" + "".join(
        lines
    )
    assert proc.returncode == 0

    tarball = out_dir / kaggle_session.STATE_TARBALL
    assert tarball.exists()
    assert kaggle_session._tarball_gen(tarball, repo / "runs" / "gpu") == 1
    assert (out_dir / "gpu_latest.pt").read_bytes() == b"pt-gen1"
    assert (out_dir / "gpu_latest.pth").read_bytes() == b"pth-gen1"

    child_pid = int(child_pid_file.read_text(encoding="utf-8"))
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)


def test_keep_shards_default_24_and_cli_override(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert kaggle_session.KEEP_SHARDS == 24
    repo = tmp_path / "repo"
    run_dir = repo / "runs" / "gpu"
    shards_dir = run_dir / "shards"
    ckpt_dir = repo / "checkpoints"
    shards_dir.mkdir(parents=True)
    ckpt_dir.mkdir(parents=True)
    monkeypatch.setattr(kaggle_session, "REPO_ROOT", repo)
    monkeypatch.setattr(kaggle_session, "CKPT_DIR", ckpt_dir)

    pt = ckpt_dir / "gpu_gen0026.pt"
    pth = ckpt_dir / "gpu_gen0026.pth"
    pt.write_bytes(b"pt")
    pth.write_bytes(b"pth")
    state = {
        "completed_gen": 26,
        "total_games": 1000,
        "latest_pt": str(pt),
        "latest_pth": str(pth),
    }
    (run_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")
    for gen in range(1, 27):
        (shards_dir / f"gen_{gen:04d}.npy").write_bytes(b"shard")

    out_default = tmp_path / "out_default"
    kaggle_session.package(run_dir, "gpu", out_default)
    with tarfile.open(out_default / kaggle_session.STATE_TARBALL, "r:gz") as tf:
        default_shards = sorted(
            name for name in tf.getnames() if name.endswith(".npy")
        )
    assert len(default_shards) == 24
    assert default_shards[0].endswith("gen_0003.npy")
    assert default_shards[-1].endswith("gen_0026.npy")

    out_cli = tmp_path / "out_cli"
    kaggle_session.main(
        [
            "--package-only",
            "--run-dir",
            str(run_dir),
            "--output-dir",
            str(out_cli),
            "--keep-shards",
            "5",
        ]
    )
    with tarfile.open(out_cli / kaggle_session.STATE_TARBALL, "r:gz") as tf:
        cli_shards = sorted(
            name for name in tf.getnames() if name.endswith(".npy")
        )
    assert len(cli_shards) == 5
    assert cli_shards[0].endswith("gen_0022.npy")

    with pytest.raises(ValueError, match="keep_shards"):
        kaggle_session.package(run_dir, "gpu", out_cli, keep_shards=0)
    with pytest.raises(SystemExit) as exc_info:
        kaggle_session.main(["--package-only", "--keep-shards", "0"])
    assert exc_info.value.code == 2


def test_periodic_checkpoint_and_session_honor_keep_shards(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    run_dir = repo / "runs" / "gpu"
    out_dir = tmp_path / "out"
    monkeypatch.setattr(kaggle_session, "REPO_ROOT", repo)
    monkeypatch.setattr(kaggle_session, "CKPT_DIR", repo / "checkpoints")

    for gen in range(1, 6):
        _write_live_state(repo, run_dir, "gpu", gen=gen)

    now = [5000.0]
    monkeypatch.setattr(kaggle_session.time, "monotonic", lambda: now[0])
    sig, _ = kaggle_session._maybe_checkpoint_line(
        line="[2026-12-25] Gen 0005 COMPLETE | total_games=500",
        run_dir=run_dir,
        prefix="gpu",
        out_dir=out_dir,
        initial_sig=None,
        last_packaged_sig=None,
        last_package_time=0.0,
        package_interval_mins=45.0,
        keep_shards=2,
    )
    assert sig is not None and sig[0] == 5
    with tarfile.open(out_dir / kaggle_session.STATE_TARBALL, "r:gz") as tf:
        periodic_shards = sorted(
            name for name in tf.getnames() if name.endswith(".npy")
        )
    assert [pathlib.Path(n).name for n in periodic_shards] == [
        "gen_0004.npy",
        "gen_0005.npy",
    ]

    seen_keep_shards: list[int] = []
    monkeypatch.setattr(kaggle_session, "restore", lambda *_a, **_kw: True)

    def _spy_train(
        _run: pathlib.Path,
        _prefix: str,
        _hours: float,
        _hard: float,
        _extra: list[str],
        **kwargs: object,
    ) -> tuple[int, bool]:
        keep_val = kwargs["keep_shards"]
        assert isinstance(keep_val, int)
        seen_keep_shards.append(keep_val)
        return 0, False

    monkeypatch.setattr(kaggle_session, "train", _spy_train)
    out_sess = tmp_path / "out_sess"
    kaggle_session.main(
        [
            "--input-root",
            str(tmp_path / "in"),
            "--output-dir",
            str(out_sess),
            "--run-dir",
            str(run_dir),
            "--keep-shards",
            "3",
        ]
    )
    assert seen_keep_shards == [3]
    with tarfile.open(out_sess / kaggle_session.STATE_TARBALL, "r:gz") as tf:
        final_shards = sorted(
            name for name in tf.getnames() if name.endswith(".npy")
        )
    assert [pathlib.Path(n).name for n in final_shards] == [
        "gen_0003.npy",
        "gen_0004.npy",
        "gen_0005.npy",
    ]


def test_package_and_restore_include_companion_own_shards(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    run_dir = repo / "runs" / "gpu"
    shards_dir = run_dir / "shards"
    ckpt_dir = repo / "checkpoints"
    shards_dir.mkdir(parents=True)
    ckpt_dir.mkdir(parents=True)
    monkeypatch.setattr(kaggle_session, "REPO_ROOT", repo)
    monkeypatch.setattr(kaggle_session, "CKPT_DIR", ckpt_dir)

    pt = ckpt_dir / "gpu_gen0004.pt"
    pth = ckpt_dir / "gpu_gen0004.pth"
    pt.write_bytes(b"pt")
    pth.write_bytes(b"pth")
    state = {
        "completed_gen": 4,
        "total_games": 400,
        "latest_pt": str(pt),
        "latest_pth": str(pth),
    }
    (run_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")
    for gen in range(1, 5):
        (shards_dir / f"gen_{gen:04d}.npy").write_bytes(b"shard")
        (shards_dir / f"gen_{gen:04d}.own.npy").write_bytes(b"own")

    out_dir = tmp_path / "out"
    kaggle_session.package(run_dir, "gpu", out_dir, keep_shards=2)
    tar_path = out_dir / kaggle_session.STATE_TARBALL
    with tarfile.open(tar_path, "r:gz") as tf:
        shard_members = sorted(
            name for name in tf.getnames() if "/shards/" in name
        )
    assert shard_members == [
        "runs/gpu/shards/gen_0003.npy",
        "runs/gpu/shards/gen_0003.own.npy",
        "runs/gpu/shards/gen_0004.npy",
        "runs/gpu/shards/gen_0004.own.npy",
    ]

    repo2 = tmp_path / "repo2"
    repo2.mkdir()
    monkeypatch.setattr(kaggle_session, "REPO_ROOT", repo2)
    monkeypatch.setattr(kaggle_session, "CKPT_DIR", repo2 / "checkpoints")
    ok = kaggle_session.restore(
        tmp_path, repo2 / "runs" / "gpu", state_path=tar_path, reexport_pt=False
    )
    assert ok is True
    assert (
        repo2 / "runs" / "gpu" / "shards" / "gen_0004.own.npy"
    ).read_bytes() == b"own"


@pytest.mark.parametrize("arch", ["v1", "v2"])
def test_reexport_pt_from_pth_supports_v1_and_v2(
    tmp_path: pathlib.Path, arch: str
) -> None:
    torch_mod = pytest.importorskip("torch")
    net_mod = pytest.importorskip("net")

    torch_mod.manual_seed(19)
    model = net_mod.build_net(arch, 9, num_filters=8, num_blocks=2)
    model.eval()
    pth_path = tmp_path / f"ckpt_{arch}.pth"
    pt_path = tmp_path / f"ckpt_{arch}.pt"
    torch_mod.save(model.state_dict(), pth_path)

    kaggle_session._reexport_pt_from_pth(pth_path, pt_path)
    assert pt_path.exists()
    scripted = torch_mod.jit.load(str(pt_path), map_location="cpu")
    scripted.eval()
    x = torch_mod.randn((2, 9, 9, 9), dtype=torch_mod.float32)
    with torch_mod.no_grad():
        eager_out = model(x)
        jit_out = scripted(x)
    assert len(jit_out) == 3
    for eager_t, jit_t in zip(eager_out, jit_out, strict=True):
        assert torch_mod.allclose(eager_t, jit_t, atol=1e-5)


def test_package_skips_temporary_checkpoint_suffixes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Fails without the suffix filter because package() adds .tmp and .seed.
    repo = tmp_path / "repo"
    run_dir = repo / "runs" / "gpu"
    ckpt_dir = repo / "checkpoints"
    out_dir = tmp_path / "out"
    monkeypatch.setattr(kaggle_session, "REPO_ROOT", repo)
    monkeypatch.setattr(kaggle_session, "CKPT_DIR", ckpt_dir)

    _write_live_state(repo, run_dir, "gpu", gen=135)
    (ckpt_dir / "gpu_gen0135_b6c64.pt").write_bytes(b"pt-upg")
    (ckpt_dir / "gpu_gen0135_b6c64.pth").write_bytes(b"pth-upg")
    for temp_name in (
        "gpu_gen0135.pt.tmp",
        "gpu_gen0135.pth.tmp",
        "gpu_gen0000.pth.seed",
        "gpu_gen0135_b6c64.pt.tmp",
    ):
        (ckpt_dir / temp_name).write_bytes(b"partial")

    kaggle_session.package(run_dir, "gpu", out_dir)
    tar_path = out_dir / kaggle_session.STATE_TARBALL
    with tarfile.open(tar_path, "r:gz") as tf:
        names = set(tf.getnames())
    assert "checkpoints/gpu_gen0135.pt" in names
    assert "checkpoints/gpu_gen0135.pth" in names
    assert "checkpoints/gpu_gen0135_b6c64.pt" in names
    assert "checkpoints/gpu_gen0135_b6c64.pth" in names
    assert not any(name.endswith((".tmp", ".seed")) for name in names)

    repo2 = tmp_path / "repo2"
    repo2.mkdir()
    monkeypatch.setattr(kaggle_session, "REPO_ROOT", repo2)
    monkeypatch.setattr(kaggle_session, "CKPT_DIR", repo2 / "checkpoints")
    assert kaggle_session.restore(
        tmp_path, repo2 / "runs" / "gpu", state_path=tar_path, reexport_pt=False
    )


def test_package_snapshots_state_json_before_collecting_members(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Fails without the byte snapshot because tar.add reads the newer file.
    import os  # noqa: PLC0415

    repo = tmp_path / "repo"
    run_dir = repo / "runs" / "gpu"
    out_dir = tmp_path / "out"
    monkeypatch.setattr(kaggle_session, "REPO_ROOT", repo)
    monkeypatch.setattr(kaggle_session, "CKPT_DIR", repo / "checkpoints")

    _write_live_state(repo, run_dir, "gpu", gen=1)
    state_path = run_dir / "state.json"
    expected_bytes = state_path.read_bytes()
    old_mtime = 1_700_000_000
    os.utime(state_path, (old_mtime, old_mtime))

    real_collect = kaggle_session._collect_kept_shards

    def _advance_state(
        rdir: pathlib.Path, keep_shards: int
    ) -> list[pathlib.Path]:
        _write_live_state(repo, rdir, "gpu", gen=2)
        os.utime(state_path, (old_mtime + 500, old_mtime + 500))
        return real_collect(rdir, keep_shards)

    monkeypatch.setattr(kaggle_session, "_collect_kept_shards", _advance_state)
    kaggle_session.package(run_dir, "gpu", out_dir)

    with tarfile.open(out_dir / kaggle_session.STATE_TARBALL, "r:gz") as tf:
        info = tf.getmember("runs/gpu/state.json")
        fobj = tf.extractfile(info)
        assert fobj is not None
        archived_bytes = fobj.read()
        names = set(tf.getnames())
    assert archived_bytes == expected_bytes
    assert info.size == len(expected_bytes)
    assert info.mtime == old_mtime
    assert "checkpoints/gpu_gen0001.pth" in names
    assert "checkpoints/gpu_gen0002.pth" not in names


def test_restore_unlinks_state_json_on_reexport_failure(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Fails without cleanup because state.json stays and package() writes it.
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(kaggle_session, "REPO_ROOT", repo)
    monkeypatch.setattr(kaggle_session, "CKPT_DIR", repo / "checkpoints")

    tar_path = tmp_path / kaggle_session.STATE_TARBALL
    _write_valid_tarball(tar_path, gen=135)
    run_dir = repo / "runs" / "gpu"

    def _fail_reexport(pth_path: pathlib.Path, pt_path: pathlib.Path) -> None:
        del pth_path, pt_path
        assert (run_dir / "state.json").exists()
        raise RuntimeError("reexport failed")

    with pytest.raises(RuntimeError, match="reexport failed"):
        kaggle_session.restore(
            tmp_path, run_dir, state_path=tar_path, reexport_fn=_fail_reexport
        )
    assert not (run_dir / "state.json").exists()
    out_dir = tmp_path / "out"
    assert kaggle_session.package(run_dir, "gpu", out_dir) is None
    assert not (out_dir / kaggle_session.STATE_TARBALL).exists()


def test_restore_unlinks_state_json_on_extract_failure(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Fails without cleanup because a partial extract leaves state.json behind.
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(kaggle_session, "REPO_ROOT", repo)
    monkeypatch.setattr(kaggle_session, "CKPT_DIR", repo / "checkpoints")

    tar_path = tmp_path / kaggle_session.STATE_TARBALL
    _write_valid_tarball(tar_path, gen=135)
    run_dir = repo / "runs" / "gpu"

    def _fail_extractall(
        self: tarfile.TarFile, *_args: object, **_kwargs: object
    ) -> None:
        del self
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "state.json").write_text('{"completed_gen": 135}', "utf-8")
        raise OSError("extract failed")

    monkeypatch.setattr(tarfile.TarFile, "extractall", _fail_extractall)
    with pytest.raises(OSError, match="extract failed"):
        kaggle_session.restore(
            tmp_path, run_dir, state_path=tar_path, reexport_pt=False
        )
    assert not (run_dir / "state.json").exists()


def test_tarball_gen_skips_truncated_gzip_candidate(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Fails without catching EOFError when a gzip stream ends early.
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(kaggle_session, "REPO_ROOT", repo)
    monkeypatch.setattr(kaggle_session, "CKPT_DIR", repo / "checkpoints")

    input_root = tmp_path / "input"
    good_dir = input_root / "a_good"
    bad_dir = input_root / "b_bad"
    good_dir.mkdir(parents=True)
    bad_dir.mkdir(parents=True)
    _write_valid_tarball(good_dir / kaggle_session.STATE_TARBALL, gen=10)

    bad_path = bad_dir / kaggle_session.STATE_TARBALL
    with tarfile.open(bad_path, "w:gz") as tar:
        _add_bytes(tar, "runs/gpu/state.json", b'{"completed_gen": 200}')
        _add_bytes(tar, "runs/gpu/shards/gen_0200.npy", bytes(range(256)) * 200)
    raw = bad_path.read_bytes()
    bad_path.write_bytes(raw[: len(raw) // 2])

    run_dir = repo / "runs" / "gpu"
    assert kaggle_session._tarball_gen(bad_path, run_dir) == -1
    assert kaggle_session.restore(input_root, run_dir, reexport_pt=False)
    state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    assert state["completed_gen"] == 10


def test_restore_keeps_existing_state_json(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    run_dir = repo / "runs" / "gpu"
    run_dir.mkdir(parents=True)
    monkeypatch.setattr(kaggle_session, "REPO_ROOT", repo)
    monkeypatch.setattr(kaggle_session, "CKPT_DIR", repo / "checkpoints")

    existing = run_dir / "state.json"
    existing.write_text('{"completed_gen": 7}', encoding="utf-8")
    assert kaggle_session.restore(
        tmp_path,
        run_dir,
        state_path=tmp_path / "missing.tar.gz",
        reexport_pt=False,
    )
    assert existing.read_text(encoding="utf-8") == '{"completed_gen": 7}'


def test_hard_stop_skips_when_done_event_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Fails without the done_event guard because _hard_stop still signals.
    import threading  # noqa: PLC0415

    callbacks: list[Any] = []

    class _FakeTimer:
        """Minimal timer double that captures the scheduled callback."""

        def __init__(self, _delay: float, callback: Any) -> None:
            self.daemon = False
            callbacks.append(callback)

        def start(self) -> None:
            pass

    signals: list[tuple[int, int]] = []
    monkeypatch.setattr(kaggle_session.threading, "Timer", _FakeTimer)
    monkeypatch.setattr(
        kaggle_session,
        "_signal_pg",
        lambda pid, sig: signals.append((pid, sig)),
    )

    done = threading.Event()
    done.set()
    flag = [False]
    proc: Any = types.SimpleNamespace(pid=4242)
    kaggle_session._start_watchdogs(
        proc,
        hard_hours=1.0,
        hard_stopped_flag=flag,
        stop=None,
        done_event=done,
        grace_secs=0.0,
    )
    callbacks[0]()
    assert flag == [False]
    assert signals == []


def test_train_sets_done_event_immediately_after_wait(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading  # noqa: PLC0415

    repo = tmp_path / "repo"
    run_dir = repo / "runs" / "gpu"
    monkeypatch.setattr(kaggle_session, "REPO_ROOT", repo)
    seen_events: list[threading.Event] = []
    set_before_finally: list[bool] = []

    class _FakeWatchdog:
        """Minimal timer double for train() cleanup."""

        def cancel(self) -> None:
            pass

    def _fake_watchdogs(*args: Any, **kwargs: Any) -> _FakeWatchdog:
        del kwargs
        seen_events.append(args[4])
        return _FakeWatchdog()

    class _FakeProc:
        """Minimal Popen double recording done_event before finally cleanup."""

        pid = 1234
        stdout = iter(())

        def poll(self) -> int:
            set_before_finally.append(seen_events[0].is_set())
            return 0

    monkeypatch.setattr(
        kaggle_session.subprocess, "Popen", lambda *_a, **_kw: _FakeProc()
    )
    monkeypatch.setattr(kaggle_session, "_start_watchdogs", _fake_watchdogs)
    monkeypatch.setattr(kaggle_session, "_wait_or_kill", lambda _p, _g: 2)

    rc, hard_stopped = kaggle_session.train(run_dir, "gpu", 1.0, 2.0, [])
    assert (rc, hard_stopped) == (2, False)
    assert set_before_finally == [True]


def test_package_reuses_state_and_survives_mirror_oserror(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Fails without passing state and catching OSError from mirror_latest.
    repo = tmp_path / "repo"
    run_dir = repo / "runs" / "gpu"
    out_dir = tmp_path / "out"
    monkeypatch.setattr(kaggle_session, "REPO_ROOT", repo)
    monkeypatch.setattr(kaggle_session, "CKPT_DIR", repo / "checkpoints")
    expected_state = _write_live_state(repo, run_dir, "gpu", gen=3)

    real_read_text = pathlib.Path.read_text
    state_reads: list[pathlib.Path] = []

    def _spy_read_text(self: pathlib.Path, *args: Any, **kwargs: Any) -> str:
        if self.name == "state.json":
            state_reads.append(self)
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", _spy_read_text)

    def _fail_copy(_src: pathlib.Path, _dst: pathlib.Path) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(kaggle_session, "_atomic_copy", _fail_copy)
    sig = kaggle_session.package(run_dir, "gpu", out_dir)
    assert state_reads == []
    assert sig == (3, str(expected_state["latest_pth"]), False)
    assert (out_dir / kaggle_session.STATE_TARBALL).exists()


def test_mirror_latest_uses_explicit_state_without_reading_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    run_dir = repo / "runs" / "gpu"
    out_dir = tmp_path / "out"
    monkeypatch.setattr(kaggle_session, "REPO_ROOT", repo)
    monkeypatch.setattr(kaggle_session, "CKPT_DIR", repo / "checkpoints")
    _write_live_state(repo, run_dir, "gpu", gen=1)

    assert not kaggle_session.mirror_latest(run_dir, "gpu", out_dir, state={})
    assert not out_dir.exists()


def test_parse_args_rejects_negative_package_interval() -> None:
    args = kaggle_session._parse_args(["--package-interval-mins", "0"])
    assert args.package_interval_mins == 0.0
    with pytest.raises(SystemExit) as exc_info:
        kaggle_session._parse_args(["--package-interval-mins", "-0.5"])
    assert exc_info.value.code == 2


def test_reexport_pt_from_pth_cleans_temp_file_on_failure(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pth_path = tmp_path / "model.pth"
    pt_path = tmp_path / "model.pt"
    pth_path.write_bytes(b"weights")
    pt_path.write_bytes(b"old-pt")

    class _Model:
        pass

    class _FailScripted:
        def save(self, path: str) -> None:
            pathlib.Path(path).write_bytes(b"partial-pt")
            raise RuntimeError("save boom")

    fake_torch: Any = types.ModuleType("torch")
    fake_torch.jit = types.SimpleNamespace(script=lambda _m: _FailScripted())
    fake_net: Any = types.ModuleType("net")
    fake_net.load_checkpoint = lambda _p: (_Model(), ("v1", 8, 2))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "net", fake_net)

    with pytest.raises(RuntimeError, match="save boom"):
        kaggle_session._reexport_pt_from_pth(pth_path, pt_path)
    assert pt_path.read_bytes() == b"old-pt"
    assert list(tmp_path.glob("*.tmp")) == []


def test_collect_kept_shards_sorts_by_integer_generation(
    tmp_path: pathlib.Path,
) -> None:
    run_dir = tmp_path / "run"
    shards_dir = run_dir / "shards"
    shards_dir.mkdir(parents=True)
    for name in ("gen_9999.npy", "gen_09999.npy", "gen_10000.npy"):
        (shards_dir / name).write_bytes(b"s")

    kept = kaggle_session._collect_kept_shards(run_dir, keep_shards=2)
    assert [p.name for p in kept] == ["gen_9999.npy", "gen_10000.npy"]


def test_min_restore_gen_guard_and_skips_packaging_on_failure(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(kaggle_session, "REPO_ROOT", repo)
    monkeypatch.setattr(kaggle_session, "CKPT_DIR", repo / "checkpoints")

    assert kaggle_session._parse_args([]).min_restore_gen == 0
    assert (
        kaggle_session._parse_args(["--min-restore-gen", "62"]).min_restore_gen
        == 62
    )
    with pytest.raises(SystemExit) as exc_info:
        kaggle_session._parse_args(["--min-restore-gen", "-1"])
    assert exc_info.value.code == 2

    run_dir = repo / "runs" / "gpu"
    empty_in = tmp_path / "empty_in"
    empty_in.mkdir()
    with pytest.raises(ValueError, match="min_restore_gen"):
        kaggle_session.restore(empty_in, run_dir, min_restore_gen=-1)

    # Missing tarball fails fast without creating state.json.
    with pytest.raises(RuntimeError, match="requires prior state"):
        kaggle_session.restore(empty_in, run_dir, min_restore_gen=62)
    assert not (run_dir / "state.json").exists()

    # Stale tarball fails before extraction.
    old_in = tmp_path / "old_in"
    (old_in / "prev").mkdir(parents=True)
    _write_valid_tarball(old_in / "prev" / kaggle_session.STATE_TARBALL, gen=50)
    with pytest.raises(RuntimeError, match="at gen 50, below"):
        kaggle_session.restore(
            old_in, run_dir, reexport_pt=False, min_restore_gen=62
        )
    assert not (run_dir / "state.json").exists()

    # Tarball meeting min_restore_gen restores cleanly.
    ok_in = tmp_path / "ok_in"
    (ok_in / "prev").mkdir(parents=True)
    _write_valid_tarball(ok_in / "prev" / kaggle_session.STATE_TARBALL, gen=62)
    assert (
        kaggle_session.restore(
            ok_in, run_dir, reexport_pt=False, min_restore_gen=62
        )
        is True
    )
    assert (run_dir / "state.json").exists()

    # Existing state below min_restore_gen raises in main() and skips package().
    out_dir = tmp_path / "out"
    packaged: list[pathlib.Path] = []
    monkeypatch.setattr(
        kaggle_session,
        "package",
        lambda _r, _p, out, **_kw: packaged.append(out),
    )
    with pytest.raises(RuntimeError, match="Existing state"):
        kaggle_session.main(
            [
                "--input-root",
                str(ok_in),
                "--output-dir",
                str(out_dir),
                "--min-restore-gen",
                "100",
            ]
        )
    assert packaged == []
    assert not out_dir.exists()
