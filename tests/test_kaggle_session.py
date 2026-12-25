"""Unit tests for tools/kaggle_session.py restore safety and exit codes."""

import importlib.util
import io
import json
import pathlib
import sys
import tarfile

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "kaggle_session",
    pathlib.Path(__file__).resolve().parents[1] / "tools" / "kaggle_session.py",
)
assert _SPEC is not None and _SPEC.loader is not None
kaggle_session = importlib.util.module_from_spec(_SPEC)
sys.modules["kaggle_session"] = kaggle_session
_SPEC.loader.exec_module(kaggle_session)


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
        run_dir: pathlib.Path, prefix: str, out_dir: pathlib.Path
    ) -> None:
        del run_dir, prefix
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
