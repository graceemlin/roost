"""Runs one time-boxed Kaggle training session and packages resumable state.

Kaggle notebooks give ~30 free GPU-hours/week (2x T4) in sessions of at most
12 hours. This helper chains sessions:

  1. Restore: finds the newest ``roost_state.tar.gz`` under ``--input-root``
     (attach the previous run's notebook output as an input) and unpacks it
     into the repo. With no prior state, training starts fresh from random
     Gen 0 weights.
  2. Train: runs ``tools/train_loop.py`` with a soft ``--max-hours`` budget
     (it stops cleanly between generations) and a hard wall-clock kill as a
     backstop. A killed generation is simply redone next session.
  3. Package: writes ``roost_state.tar.gz`` (state, metrics, log, latest
     checkpoints, recent replay shards) plus ``<prefix>_latest.pt/.pth`` to
     ``--output-dir`` so they persist as the notebook's output.

Example:
    python3 tools/kaggle_session.py --hours 10.5 -- \
        --games-scale 2 --selfplay-procs 2 --gpus 2
"""

import argparse
from collections.abc import Callable
import contextlib
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
CKPT_DIR = REPO_ROOT / "checkpoints"
STATE_TARBALL = "roost_state.tar.gz"
# Replay shards kept in the tarball (largest curriculum window is 16 gens).
KEEP_SHARDS = 16

_SAFE_SHARD_RE = re.compile(r"gen_[A-Za-z0-9_-]+\.npy")
_SAFE_CKPT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.(?:pt|pth)")


def log(msg: str) -> None:
    """Prints a timestamped log line immediately."""
    print(f"[kaggle_session {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _normalize_tar_path(name: str) -> pathlib.PurePosixPath | None:
    """Returns a safe relative POSIX path for a tar member, or None."""
    if not name or name.startswith("/") or "\\" in name:
        return None
    if ".." in name.split("/"):
        return None
    norm = pathlib.PurePosixPath(name)
    if not norm.parts or norm.is_absolute() or ".." in norm.parts:
        return None
    return norm


def _rel_run_posix(run_dir: pathlib.Path) -> pathlib.PurePosixPath:
    """Returns ``run_dir`` relative to ``REPO_ROOT`` as a PurePosixPath."""
    rel = run_dir.resolve().relative_to(REPO_ROOT.resolve())
    return pathlib.PurePosixPath(*rel.parts)


def _is_allowed_member(
    norm: pathlib.PurePosixPath, rel_run: pathlib.PurePosixPath
) -> bool:
    """Returns True if ``norm`` matches the resumable state allowlist."""
    if norm in {
        rel_run / "state.json",
        rel_run / "metrics.jsonl",
        rel_run / "train.log",
    }:
        return True
    if norm.parent == rel_run / "shards":
        return bool(_SAFE_SHARD_RE.fullmatch(norm.name))
    if norm.parent == pathlib.PurePosixPath("checkpoints"):
        return ".." not in norm.name and bool(
            _SAFE_CKPT_RE.fullmatch(norm.name)
        )
    return False


def _tarball_gen(
    path: pathlib.Path, run_dir: pathlib.Path | None = None
) -> int:
    """Returns ``completed_gen`` recorded inside a state tarball (or -1)."""
    target_state = (
        _rel_run_posix(run_dir) / "state.json" if run_dir is not None else None
    )
    try:
        with tarfile.open(path, "r:gz") as tar:
            for member in tar.getmembers():
                if not member.isfile() or member.issym() or member.islnk():
                    continue
                norm = _normalize_tar_path(member.name)
                if norm is None:
                    continue
                matches = (
                    norm == target_state
                    if target_state is not None
                    else norm.name == "state.json"
                )
                if matches:
                    fobj = tar.extractfile(member)
                    if fobj is not None:
                        return int(json.load(fobj)["completed_gen"])
    except (OSError, tarfile.TarError, KeyError, ValueError):
        return -1
    return -1


def _reexport_pt_from_pth(
    pth_path: pathlib.Path, pt_path: pathlib.Path
) -> None:
    """Re-exports a TorchScript ``.pt`` from a weights-only ``.pth`` file."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import torch  # noqa: PLC0415

    import macros  # noqa: PLC0415
    import net  # noqa: PLC0415

    state_dict = torch.load(pth_path, map_location="cpu", weights_only=True)
    stem = state_dict["conv_block.conv1.weight"]
    channels = int(stem.shape[0])
    num_blocks = sum(
        1
        for key in state_dict
        if re.fullmatch(r"res_blocks\.\d+\.conv1\.weight", str(key))
    )
    model = net.Net(macros.BOARD_SIZE, channels, num_blocks)
    model.load_state_dict(state_dict)
    model.eval()
    tmp_pt = pt_path.with_name(pt_path.name + ".tmp")
    torch.jit.script(model).save(str(tmp_pt))
    os.replace(tmp_pt, pt_path)


def _select_safe_members(
    tar: tarfile.TarFile, run_dir: pathlib.Path, reexport_pt: bool
) -> tuple[
    list[tarfile.TarInfo],
    list[tuple[pathlib.Path, pathlib.Path]],
    list[pathlib.Path],
]:
    """Validates all tar members and separates paired ``.pt`` files."""
    rel_run = _rel_run_posix(run_dir)
    allowed_dirs = {
        pathlib.PurePosixPath(*base.parts[:idx])
        for base in (rel_run / "shards", pathlib.PurePosixPath("checkpoints"))
        for idx in range(1, len(base.parts) + 1)
    }
    regular_members: list[tuple[tarfile.TarInfo, pathlib.PurePosixPath]] = []
    for member in tar.getmembers():
        norm = _normalize_tar_path(member.name)
        if norm is None:
            raise ValueError(f"Unsafe tarball member path: {member.name!r}")
        if member.isdir() and not member.issym() and not member.islnk():
            if norm in allowed_dirs:
                continue
            raise ValueError(f"Disallowed tarball directory: {member.name!r}")
        if not member.isfile() or member.issym() or member.islnk():
            raise ValueError(
                f"Disallowed non-regular tarball member: {member.name!r}"
            )
        if not _is_allowed_member(norm, rel_run):
            raise ValueError(f"Disallowed tarball member: {member.name!r}")
        regular_members.append((member, norm))

    ckpt_dir_posix = pathlib.PurePosixPath("checkpoints")
    pth_norms = {
        norm
        for _, norm in regular_members
        if norm.parent == ckpt_dir_posix and norm.suffix == ".pth"
    }
    safe_members: list[tarfile.TarInfo] = []
    reexport_pairs: list[tuple[pathlib.Path, pathlib.Path]] = []
    orphan_pts: list[pathlib.Path] = []
    for member, norm in regular_members:
        if norm.parent == ckpt_dir_posix and norm.suffix == ".pt":
            matching_pth = norm.with_suffix(".pth")
            if reexport_pt and matching_pth in pth_norms:
                reexport_pairs.append(
                    (REPO_ROOT / matching_pth, REPO_ROOT / norm)
                )
                continue
            if matching_pth not in pth_norms:
                orphan_pts.append(REPO_ROOT / norm)
        safe_members.append(member)
    return safe_members, reexport_pairs, orphan_pts


def restore(
    input_root: pathlib.Path,
    run_dir: pathlib.Path,
    state_path: pathlib.Path | None = None,
    reexport_pt: bool = True,
    reexport_fn: Callable[[pathlib.Path, pathlib.Path], None] | None = None,
) -> bool:
    """Unpacks a validated prior state tarball into ``REPO_ROOT``.

    Uses ``state_path`` when given, else scans ``input_root`` for the most
    advanced ``roost_state.tar.gz``. Re-exports paired ``.pt`` checkpoints
    from ``weights_only=True`` ``.pth`` weights when ``reexport_pt`` is True.

    Returns:
        True if prior state was restored.
    """
    if (run_dir / "state.json").exists():
        log(f"State already present in {run_dir}; skipping restore.")
        return True
    if state_path is not None:
        if not state_path.exists():
            raise FileNotFoundError(f"State tarball not found: {state_path}")
        best = state_path
    else:
        candidates = (
            sorted(input_root.rglob(STATE_TARBALL))
            if input_root.exists()
            else []
        )
        if not candidates:
            log(f"No {STATE_TARBALL} under {input_root}; starting fresh Gen 0.")
            return False
        best = max(candidates, key=lambda p: _tarball_gen(p, run_dir))
    log(f"Restoring gen {_tarball_gen(best, run_dir)} from {best}")
    with tarfile.open(best, "r:gz") as tar:
        safe_members, reexport_pairs, orphan_pts = _select_safe_members(
            tar, run_dir, reexport_pt=reexport_pt
        )
        tar.extractall(REPO_ROOT, members=safe_members, filter="data")
    for orphan in orphan_pts:
        log(
            f"Warning: keeping orphan TorchScript file {orphan} "
            "(no matching .pth in archive)."
        )
    exporter = reexport_fn if reexport_fn is not None else _reexport_pt_from_pth
    for pth_path, pt_path in reexport_pairs:
        exporter(pth_path, pt_path)
    return (run_dir / "state.json").exists()


def train(
    run_dir: pathlib.Path,
    prefix: str,
    hours: float,
    hard_hours: float,
    extra: list[str],
) -> tuple[int, bool]:
    """Runs train_loop.py under soft and hard time budgets.

    Returns:
        Tuple ``(return_code, hard_stopped)`` where ``hard_stopped`` is True
        when the hard wall-clock timer terminated the trainer.
    """
    cmd = [
        sys.executable,
        "-u",
        str(REPO_ROOT / "tools" / "train_loop.py"),
        "--run-dir",
        str(run_dir),
        "--ckpt-prefix",
        prefix,
        "--max-hours",
        str(hours),
    ]
    cmd += extra
    log("Launching: " + " ".join(cmd))
    run_dir.mkdir(parents=True, exist_ok=True)
    hard_stopped = False
    with (run_dir / "train.log").open("a", encoding="utf-8") as logf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )

        def _hard_stop() -> None:
            """Sends SIGTERM to the trainer process group at hard_hours."""
            nonlocal hard_stopped
            hard_stopped = True
            log("Hard time limit reached; terminating trainer.")
            # Whole group: includes generate_data_pcr / train_net children.
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)

        watchdog = threading.Timer(hard_hours * 3600.0, _hard_stop)
        watchdog.daemon = True
        watchdog.start()
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    sys.stdout.write(line)
                    logf.write(line)
                    logf.flush()
            try:
                rc = proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.kill()
                rc = proc.wait()
            return rc, hard_stopped
        finally:
            watchdog.cancel()


def package(run_dir: pathlib.Path, prefix: str, out_dir: pathlib.Path) -> None:
    """Writes the resumable state tarball and latest checkpoints."""
    state_path = run_dir / "state.json"
    if not state_path.exists():
        log("No state.json; nothing to package.")
        return
    state = json.loads(state_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    members: list[pathlib.Path] = [state_path]
    for name in ("metrics.jsonl", "train.log"):
        if (run_dir / name).exists():
            members.append(run_dir / name)
    shards = sorted((run_dir / "shards").glob("gen_*.npy"))[-KEEP_SHARDS:]
    members += shards
    for key in ("latest_pt", "latest_pth"):
        path = pathlib.Path(state[key])
        if not path.exists():
            path = CKPT_DIR / path.name
        if path.exists():
            members.append(path)
    # Keep milestone checkpoints (every 5th gen) and arch-upgrade anchors.
    members += sorted(CKPT_DIR.glob(f"{prefix}_gen*[05].pt*"))
    members += sorted(CKPT_DIR.glob(f"{prefix}_gen*_b*c*.pt*"))

    tmp = out_dir / (STATE_TARBALL + ".tmp")
    with tarfile.open(tmp, "w:gz", compresslevel=1) as tar:
        for path in dict.fromkeys(members):
            tar.add(path, arcname=str(path.resolve().relative_to(REPO_ROOT)))
    tmp.replace(out_dir / STATE_TARBALL)
    for key in ("latest_pt", "latest_pth"):
        src = pathlib.Path(state[key])
        if not src.exists():
            src = CKPT_DIR / src.name
        if src.exists():
            shutil.copy2(src, out_dir / f"{prefix}_latest{src.suffix}")
    size_mb = (out_dir / STATE_TARBALL).stat().st_size / 1e6
    log(
        f"Packaged gen {state['completed_gen']} "
        f"({state['total_games']} games since seed, {size_mb:.0f} MB) "
        f"-> {out_dir / STATE_TARBALL}"
    )


def main(argv: list[str] | None = None) -> None:
    """Restores, trains for a time budget, and packages state."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-root", default="/kaggle/input")
    parser.add_argument(
        "--state-path",
        default=None,
        help="Explicit path to roost_state.tar.gz (skips --input-root scan).",
    )
    parser.add_argument("--output-dir", default="/kaggle/working")
    parser.add_argument("--run-dir", default="runs/gpu")
    parser.add_argument("--prefix", default="gpu")
    parser.add_argument(
        "--hours",
        type=float,
        default=10.5,
        help="Soft budget: no new generation starts after this.",
    )
    parser.add_argument(
        "--hard-hours",
        type=float,
        default=11.3,
        help="Hard kill so packaging finishes inside Kaggle's 12h limit.",
    )
    parser.add_argument(
        "--package-only", action="store_true", help="Skip restore/train."
    )
    parser.add_argument("extra", nargs="*", help="Args for train_loop.py.")
    args = parser.parse_args(argv)

    run_dir = pathlib.Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = REPO_ROOT / run_dir
    out_dir = pathlib.Path(args.output_dir)
    state_path = pathlib.Path(args.state_path) if args.state_path else None
    rc = 0
    hard_stopped = False
    try:
        if not args.package_only:
            restore(
                pathlib.Path(args.input_root),
                run_dir,
                state_path=state_path,
            )
            rc, hard_stopped = train(
                run_dir,
                args.prefix,
                args.hours,
                args.hard_hours,
                args.extra,
            )
            log(f"Trainer exited with code {rc}.")
            if rc == 3:
                log(
                    "COLLAPSE GUARD TRIPPED: Black win rate left the sane "
                    "band. Latest weights were rolled back to a pre-collapse "
                    "milestone. Inspect metrics.jsonl, then resume with "
                    "--clear-collapse in TRAIN_ARGS."
                )
    finally:
        package(run_dir, args.prefix, out_dir)
    if not hard_stopped and rc != 0:
        sys.exit(rc if rc > 0 else 1)


if __name__ == "__main__":
    main()
