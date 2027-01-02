"""Runs one time-boxed Kaggle training session and packages resumable state.

Kaggle notebooks give ~30 free GPU-hours/week (2x T4) in sessions of at most
12 hours. This helper chains sessions:

  1. Restore: finds the newest ``roost_state.tar.gz`` under ``--input-root``
     (attach the previous run's notebook output as an input) and unpacks it
     into the repo. With no prior state, training starts fresh from random
     Gen 0 weights.
  2. Train: runs ``tools/train_loop.py`` with a soft ``--max-hours`` budget
     (subtracting restore overhead; it stops cleanly between generations) and
     a hard wall-clock kill as a backstop. Latest weights are mirrored on
     every completed generation, and ``roost_state.tar.gz`` is refreshed
     periodically (default 45 min) and on ``SIGTERM`` so cancellations keep
     completed progress.
  3. Package: writes ``roost_state.tar.gz`` (state, metrics, log, latest
     checkpoints, recent replay shards) plus ``<prefix>_latest.pt/.pth`` to
     ``--output-dir`` atomically so they persist as the notebook's output.

Example:
    python3 tools/kaggle_session.py --hours 10.5 -- \
        --games-scale 2 --selfplay-procs 2 --gpus 2
"""

import argparse
from collections.abc import Callable
from collections.abc import Mapping
import contextlib
import io
import json
import os
import pathlib
import re
import signal
import subprocess
import sys
import tarfile
import threading
import time
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import macros  # noqa: E402
from tools import common  # noqa: E402

CKPT_DIR = REPO_ROOT / "checkpoints"
STATE_TARBALL = "roost_state.tar.gz"
# Replay shards kept in the tarball (matches MAX_KEPT_SHARDS).
KEEP_SHARDS = 24
DEFAULT_PACKAGE_INTERVAL_MINS = 45.0
TERM_GRACE_SECS = 5.0
_MIN_BUDGET_HOURS = 1e-6

_SAFE_SHARD_RE = re.compile(r"gen_[A-Za-z0-9_-]+(?:\.own)?\.npy")
_SAFE_CKPT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.(?:pt|pth)")
_CKPT_SUFFIXES = frozenset({".pt", ".pth"})
# Keep these patterns in sync with the log() lines in tools/train_loop.py.
_GEN_COMPLETE_RE = re.compile(r"Gen \d+ COMPLETE \|")
_TRAINER_START_RE = re.compile(r"Starting trainer at gen \d+")

StateSig = tuple[int, str, bool]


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
    except (EOFError, OSError, tarfile.TarError, KeyError, ValueError):
        return -1
    return -1


def _reexport_pt_from_pth(
    pth_path: pathlib.Path, pt_path: pathlib.Path
) -> None:
    """Re-exports a TorchScript ``.pt`` from a weights-only ``.pth`` file."""
    import torch  # noqa: PLC0415

    import net  # noqa: PLC0415

    model, _ = net.load_checkpoint(pth_path)
    pt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_pt = pt_path.with_name(pt_path.name + ".tmp")
    try:
        torch.jit.script(model).save(str(tmp_pt))
        os.replace(tmp_pt, pt_path)
    finally:
        tmp_pt.unlink(missing_ok=True)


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


def _find_restore_tarball(
    input_root: pathlib.Path,
    run_dir: pathlib.Path,
    state_path: pathlib.Path | None,
    min_restore_gen: int,
) -> tuple[pathlib.Path, int] | None:
    """Finds the tarball to restore and enforces ``min_restore_gen``."""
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
            if min_restore_gen > 0:
                raise RuntimeError(
                    f"No {STATE_TARBALL} found under {input_root}, but "
                    f"--min-restore-gen={min_restore_gen} requires prior "
                    "state. Attach the previous notebook output under "
                    "/kaggle/input or set --min-restore-gen 0 for Gen 0."
                )
            log(f"No {STATE_TARBALL} under {input_root}; starting fresh Gen 0.")
            return None
        best = max(candidates, key=lambda p: _tarball_gen(p, run_dir))
    best_gen = _tarball_gen(best, run_dir)
    if min_restore_gen > 0 and best_gen < min_restore_gen:
        raise RuntimeError(
            f"Newest {STATE_TARBALL} ({best}) is at gen {best_gen}, below "
            f"--min-restore-gen={min_restore_gen}. Attach a newer notebook "
            "version or lower --min-restore-gen."
        )
    return best, best_gen


def restore(
    input_root: pathlib.Path,
    run_dir: pathlib.Path,
    state_path: pathlib.Path | None = None,
    reexport_pt: bool = True,
    reexport_fn: Callable[[pathlib.Path, pathlib.Path], None] | None = None,
    min_restore_gen: int = 0,
) -> bool:
    """Unpacks a validated prior state tarball into ``REPO_ROOT``.

    Uses ``state_path`` when given, else scans ``input_root`` for the most
    advanced ``roost_state.tar.gz``. Re-exports paired ``.pt`` checkpoints
    from ``weights_only=True`` ``.pth`` weights when ``reexport_pt`` is True.
    When ``min_restore_gen > 0``, raises ``RuntimeError`` instead of starting
    fresh or restoring an older checkpoint.

    Returns:
        True if prior state was restored.
    """
    if min_restore_gen < 0:
        raise ValueError(
            f"min_restore_gen must be >= 0, got {min_restore_gen}."
        )
    state_file = run_dir / "state.json"
    if state_file.exists():
        if min_restore_gen > 0:
            existing = _state_signature(run_dir)
            existing_gen = existing[0] if existing is not None else -1
            if existing_gen < min_restore_gen:
                raise RuntimeError(
                    f"Existing state in {run_dir} is at gen {existing_gen}, "
                    f"below --min-restore-gen={min_restore_gen}."
                )
        log(f"State already present in {run_dir}; skipping restore.")
        return True
    found = _find_restore_tarball(
        input_root, run_dir, state_path, min_restore_gen
    )
    if found is None:
        return False
    best, best_gen = found
    log(f"Restoring gen {best_gen} from {best}")
    try:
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
        exporter = (
            reexport_fn if reexport_fn is not None else _reexport_pt_from_pth
        )
        for pth_path, pt_path in reexport_pairs:
            exporter(pth_path, pt_path)
    except BaseException:
        state_file.unlink(missing_ok=True)
        raise
    return state_file.exists()


def _signal_pg(pid: int, sig: int) -> None:
    """Sends a signal to a child process group, ignoring exited groups."""
    with contextlib.suppress(OSError):
        os.killpg(pid, sig)


class _SessionStop:
    """Lock-free signal flag, active child PID, and last packaged state."""

    def __init__(self) -> None:
        self.signal_num: int = 0
        self.child_pid: int | None = None
        self.last_packaged_sig: StateSig | None = None

    def handle_signal(self, signum: int, _frame: object) -> None:
        """Records a termination signal and forwards SIGTERM to the child."""
        if self.signal_num == 0:
            self.signal_num = signum
        pid = self.child_pid
        if pid is not None:
            _signal_pg(pid, signal.SIGTERM)


def _remaining_budget(
    budget_hours: float, elapsed_hours: float
) -> float | None:
    """Returns remaining hours, 0.0 when unlimited, or None if exhausted."""
    if budget_hours <= 0.0:
        return 0.0
    rem = budget_hours - elapsed_hours
    return rem if rem > _MIN_BUDGET_HOURS else None


_atomic_copy = common.atomic_copy


def _resolve_ckpt(raw_path: str) -> pathlib.Path:
    """Resolves a checkpoint path from state.json, falling back to CKPT_DIR."""
    path = pathlib.Path(raw_path)
    if not path.exists():
        path = CKPT_DIR / path.name
    return path


def _build_state_sig(state: Mapping[str, Any]) -> StateSig:
    """Returns a compact tuple identifying a parsed training state."""
    return (
        int(state["completed_gen"]),
        str(state.get("latest_pth", "")),
        bool(state.get("collapse")),
    )


def _state_signature(run_dir: pathlib.Path) -> StateSig | None:
    """Returns a compact tuple identifying the saved training state."""
    state_path = run_dir / "state.json"
    if not state_path.exists():
        return None
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        return _build_state_sig(state)
    except (OSError, KeyError, TypeError, ValueError):
        return None


def _wait_or_kill(proc: subprocess.Popen[str], grace_secs: float) -> int:
    """Waits for a process to exit, escalating to SIGKILL on timeout."""
    try:
        return proc.wait(timeout=grace_secs)
    except subprocess.TimeoutExpired:
        _signal_pg(proc.pid, signal.SIGKILL)
        return proc.wait()


def _terminate_proc(proc: subprocess.Popen[str], grace_secs: float) -> int:
    """Terminates a process group and waits, escalating to SIGKILL if needed."""
    if proc.poll() is None:
        _signal_pg(proc.pid, signal.SIGTERM)
    return _wait_or_kill(proc, grace_secs)


def _start_watchdogs(
    proc: subprocess.Popen[str],
    hard_hours: float,
    hard_stopped_flag: list[bool],
    stop: _SessionStop | None,
    done_event: threading.Event,
    grace_secs: float,
) -> threading.Timer | None:
    """Starts the hard-limit timer and SIGTERM escalation thread."""
    watchdog: threading.Timer | None = None
    if hard_hours > 0.0:

        def _hard_stop() -> None:
            """Sends SIGTERM to the trainer process group at hard_hours."""
            if done_event.is_set():
                return
            hard_stopped_flag[0] = True
            log("Hard time limit reached; terminating trainer.")
            # Whole group: includes generate_data_pcr / train_net children.
            _signal_pg(proc.pid, signal.SIGTERM)
            if not done_event.wait(grace_secs):
                _signal_pg(proc.pid, signal.SIGKILL)

        watchdog = threading.Timer(hard_hours * 3600.0, _hard_stop)
        watchdog.daemon = True
        watchdog.start()

    if stop is not None:

        def _watch_stop() -> None:
            while not done_event.wait(0.2):
                if stop.signal_num:
                    if not done_event.wait(grace_secs):
                        _signal_pg(proc.pid, signal.SIGKILL)
                    return

        threading.Thread(target=_watch_stop, daemon=True).start()
    return watchdog


def _maybe_checkpoint_line(
    line: str,
    run_dir: pathlib.Path,
    prefix: str,
    out_dir: pathlib.Path,
    initial_sig: StateSig | None,
    last_packaged_sig: StateSig | None,
    last_package_time: float,
    package_interval_mins: float,
    keep_shards: int = KEEP_SHARDS,
) -> tuple[StateSig | None, float]:
    """Mirrors latest weights and periodically packages on trainer markers."""
    now = time.monotonic()
    should_mirror = False
    should_package = False
    if _GEN_COMPLETE_RE.search(line):
        should_mirror = True
        if (
            package_interval_mins > 0.0
            and (now - last_package_time) >= package_interval_mins * 60.0
        ):
            should_package = True
    elif _TRAINER_START_RE.search(line):
        cur_sig = _state_signature(run_dir)
        if cur_sig is not None and cur_sig != initial_sig:
            should_mirror = True
            should_package = package_interval_mins > 0.0

    if not should_mirror:
        return last_packaged_sig, last_package_time

    try:
        if should_package:
            sig = package(run_dir, prefix, out_dir, keep_shards=keep_shards)
            if sig is not None:
                return sig, time.monotonic()
        else:
            mirror_latest(run_dir, prefix, out_dir)
    except (OSError, tarfile.TarError, json.JSONDecodeError) as exc:
        log(f"Periodic checkpoint warning: {exc}")
    return last_packaged_sig, last_package_time


def train(
    run_dir: pathlib.Path,
    prefix: str,
    hours: float,
    hard_hours: float,
    extra: list[str],
    *,
    out_dir: pathlib.Path | None = None,
    package_interval_mins: float = DEFAULT_PACKAGE_INTERVAL_MINS,
    stop: _SessionStop | None = None,
    term_grace_secs: float = TERM_GRACE_SECS,
    keep_shards: int = KEEP_SHARDS,
) -> tuple[int, bool]:
    """Runs train_loop.py under soft and hard time budgets.

    Returns:
        Tuple ``(return_code, hard_stopped)`` where ``hard_stopped`` is True
        when the hard wall-clock timer terminated the trainer.
    """
    max_hours_arg = f"{hours:.6f}" if hours > 0.0 else "0"
    cmd = [
        sys.executable,
        "-u",
        str(REPO_ROOT / "tools" / "train_loop.py"),
        "--run-dir",
        str(run_dir),
        "--ckpt-prefix",
        prefix,
        "--max-hours",
        max_hours_arg,
        *extra,
    ]
    log("Launching: " + " ".join(cmd))
    run_dir.mkdir(parents=True, exist_ok=True)
    hard_stopped_flag = [False]
    initial_sig = _state_signature(run_dir)
    last_packaged_sig: StateSig | None = None
    last_package_time = time.monotonic()
    done_event = threading.Event()

    with (run_dir / "train.log").open("a", encoding="utf-8") as logf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        if stop is not None:
            stop.child_pid = proc.pid
            if stop.signal_num:
                _signal_pg(proc.pid, signal.SIGTERM)

        watchdog = _start_watchdogs(
            proc,
            hard_hours,
            hard_stopped_flag,
            stop,
            done_event,
            term_grace_secs,
        )
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    sys.stdout.write(line)
                    logf.write(line)
                    logf.flush()
                    if out_dir is None or (
                        stop is not None and stop.signal_num
                    ):
                        continue
                    last_packaged_sig, last_package_time = (
                        _maybe_checkpoint_line(
                            line=line,
                            run_dir=run_dir,
                            prefix=prefix,
                            out_dir=out_dir,
                            initial_sig=initial_sig,
                            last_packaged_sig=last_packaged_sig,
                            last_package_time=last_package_time,
                            package_interval_mins=package_interval_mins,
                            keep_shards=keep_shards,
                        )
                    )
                    if stop is not None and last_packaged_sig is not None:
                        stop.last_packaged_sig = last_packaged_sig
            rc = _wait_or_kill(proc, term_grace_secs)
            done_event.set()
            return rc, hard_stopped_flag[0]
        finally:
            if proc.poll() is None:
                _terminate_proc(proc, term_grace_secs)
            done_event.set()
            if watchdog is not None:
                watchdog.cancel()
            if stop is not None:
                stop.child_pid = None


def mirror_latest(
    run_dir: pathlib.Path,
    prefix: str,
    out_dir: pathlib.Path,
    state: Mapping[str, Any] | None = None,
) -> bool:
    """Atomically copies latest .pt/.pth checkpoints into out_dir."""
    if state is None:
        state_path = run_dir / "state.json"
        if not state_path.exists():
            return False
        state = json.loads(state_path.read_text(encoding="utf-8"))
    copied = False
    for key in ("latest_pt", "latest_pth"):
        raw = state.get(key)
        if not raw:
            continue
        src = _resolve_ckpt(str(raw))
        if src.exists():
            _atomic_copy(src, out_dir / f"{prefix}_latest{src.suffix}")
            copied = True
    return copied


_own_path_for = macros.ownership_path_for


def _collect_kept_shards(
    run_dir: pathlib.Path, keep_shards: int
) -> list[pathlib.Path]:
    """Returns the newest ``keep_shards`` primary shards and ``.own.npy``."""
    primary = sorted(
        (
            p
            for p in (run_dir / "shards").glob("gen_*.npy")
            if not p.name.endswith(".own.npy")
        ),
        key=common.shard_sort_key,
    )[-keep_shards:]
    collected: list[pathlib.Path] = []
    for shard in primary:
        collected.append(shard)
        own_path = _own_path_for(shard)
        if own_path.exists():
            collected.append(own_path)
    return collected


def _collect_milestone_ckpts(prefix: str) -> list[pathlib.Path]:
    """Returns milestone and upgrade checkpoint paths with allowed suffixes."""
    ckpts: list[pathlib.Path] = []
    for pattern in (f"{prefix}_gen*[05].pt*", f"{prefix}_gen*_b*c*.pt*"):
        ckpts.extend(
            path
            for path in sorted(CKPT_DIR.glob(pattern))
            if path.suffix in _CKPT_SUFFIXES
        )
    return ckpts


def _collect_package_members(
    run_dir: pathlib.Path,
    prefix: str,
    state: Mapping[str, Any],
    keep_shards: int,
) -> list[pathlib.Path]:
    """Returns non-state files to archive for ``state``."""
    members = [
        run_dir / name
        for name in ("metrics.jsonl", "train.log")
        if (run_dir / name).exists()
    ]
    members += _collect_kept_shards(run_dir, keep_shards)
    for key in ("latest_pt", "latest_pth"):
        raw = state.get(key)
        if not raw:
            continue
        path = _resolve_ckpt(str(raw))
        if path.exists():
            members.append(path)
    # Keep milestone checkpoints (every 5th gen) and arch-upgrade anchors.
    members += _collect_milestone_ckpts(prefix)
    return members


def package(
    run_dir: pathlib.Path,
    prefix: str,
    out_dir: pathlib.Path,
    keep_shards: int = KEEP_SHARDS,
) -> StateSig | None:
    """Writes the resumable state tarball and latest checkpoints atomically."""
    if keep_shards < 1:
        raise ValueError(f"keep_shards must be >= 1, got {keep_shards}.")
    state_path = run_dir / "state.json"
    # Snapshot state.json bytes before listing members so a concurrent gen
    # cannot write a newer state.json into the archive than the checkpoints.
    try:
        with state_path.open("rb") as state_file:
            state_mtime = os.fstat(state_file.fileno()).st_mtime
            state_bytes = state_file.read()
    except FileNotFoundError:
        log("No state.json; nothing to package.")
        return None
    state = json.loads(state_bytes.decode("utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    members = _collect_package_members(run_dir, prefix, state, keep_shards)

    repo_root = REPO_ROOT.resolve()
    state_arcname = str(state_path.resolve().relative_to(repo_root))
    tmp = out_dir / (STATE_TARBALL + ".tmp")
    try:
        with tarfile.open(tmp, "w:gz", compresslevel=1) as tar:
            state_info = tarfile.TarInfo(name=state_arcname)
            state_info.size = len(state_bytes)
            state_info.mtime = state_mtime
            tar.addfile(state_info, io.BytesIO(state_bytes))
            for path in dict.fromkeys(members):
                try:
                    arcname = str(path.resolve().relative_to(repo_root))
                    tar.add(path, arcname=arcname)
                except FileNotFoundError:
                    continue
        tmp.replace(out_dir / STATE_TARBALL)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise

    try:
        mirror_latest(run_dir, prefix, out_dir, state=state)
    except OSError as exc:
        log(f"Mirror latest warning: {exc}")
    size_mb = (out_dir / STATE_TARBALL).stat().st_size / 1e6
    log(
        f"Packaged gen {state['completed_gen']} "
        f"({state['total_games']} games since seed, {size_mb:.0f} MB) "
        f"-> {out_dir / STATE_TARBALL}"
    )
    return _build_state_sig(state)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parses CLI arguments for a Kaggle session."""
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
        "--package-interval-mins",
        type=float,
        default=DEFAULT_PACKAGE_INTERVAL_MINS,
        help="Minutes between mid-session packages to --output-dir "
        "(>= 0; 0 disables periodic tarballs).",
    )
    parser.add_argument(
        "--package-only", action="store_true", help="Skip restore/train."
    )
    parser.add_argument(
        "--keep-shards",
        type=int,
        default=KEEP_SHARDS,
        help=f"Replay shards kept in tarball (default {KEEP_SHARDS}, >= 1).",
    )
    parser.add_argument(
        "--min-restore-gen",
        type=int,
        default=0,
        help="Fail fast unless restored state has completed_gen >= N "
        "(0 allows fresh Gen 0).",
    )
    parser.add_argument("extra", nargs="*", help="Args for train_loop.py.")
    args = parser.parse_args(argv)
    if args.package_interval_mins < 0.0:
        parser.error("--package-interval-mins must be >= 0.")
    if args.keep_shards < 1:
        parser.error("--keep-shards must be >= 1.")
    if args.min_restore_gen < 0:
        parser.error("--min-restore-gen must be >= 0.")
    return args


def _run_session(
    args: argparse.Namespace,
    run_dir: pathlib.Path,
    out_dir: pathlib.Path,
    session_start: float,
    stop: _SessionStop,
    restored_flag: list[bool] | None = None,
) -> tuple[int, bool]:
    """Restores prior state and runs the budgeted training phase."""
    state_path = pathlib.Path(args.state_path) if args.state_path else None
    restore(
        pathlib.Path(args.input_root),
        run_dir,
        state_path=state_path,
        min_restore_gen=args.min_restore_gen,
    )
    if restored_flag is not None:
        restored_flag[0] = True
    if stop.signal_num:
        log(
            f"Received signal {stop.signal_num} during restore; "
            "skipping training."
        )
        return 0, False
    elapsed_hours = (time.monotonic() - session_start) / 3600.0
    rem_soft = _remaining_budget(args.hours, elapsed_hours)
    rem_hard = _remaining_budget(args.hard_hours, elapsed_hours)
    if rem_soft is None or rem_hard is None:
        log("Session time budget exhausted during restore; skipping training.")
        return 0, False
    rc, hard_stopped = train(
        run_dir,
        args.prefix,
        rem_soft,
        rem_hard,
        args.extra,
        out_dir=out_dir,
        package_interval_mins=args.package_interval_mins,
        stop=stop,
        keep_shards=args.keep_shards,
    )
    if stop.signal_num:
        log(f"Stopped trainer on signal {stop.signal_num} (rc={rc}).")
    else:
        log(f"Trainer exited with code {rc}.")
    if rc == 3:
        log(
            "COLLAPSE GUARD TRIPPED: Black win rate left the sane band. "
            "Latest weights were rolled back to a pre-collapse milestone. "
            "Inspect metrics.jsonl, then resume with --clear-collapse in "
            "TRAIN_ARGS."
        )
    return rc, hard_stopped


def main(argv: list[str] | None = None) -> None:
    """Restores, trains for a time budget, and packages state."""
    session_start = time.monotonic()
    args = _parse_args(argv)

    run_dir = pathlib.Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = REPO_ROOT / run_dir
    out_dir = pathlib.Path(args.output_dir)
    rc = 0
    hard_stopped = False
    restored_flag = [args.package_only]
    stop = _SessionStop()
    prev_sigterm = signal.signal(signal.SIGTERM, stop.handle_signal)
    try:
        if not args.package_only:
            rc, hard_stopped = _run_session(
                args,
                run_dir,
                out_dir,
                session_start,
                stop,
                restored_flag=restored_flag,
            )
    finally:
        if not restored_flag[0]:
            log("Restore did not complete; skipping packaging.")
        else:
            cur_sig = _state_signature(run_dir)
            if (
                stop.signal_num
                and cur_sig is not None
                and cur_sig == stop.last_packaged_sig
                and (out_dir / STATE_TARBALL).exists()
            ):
                log(
                    f"Signal {stop.signal_num}: gen {cur_sig[0]} already "
                    f"packaged at {out_dir / STATE_TARBALL}; skipping re-tar."
                )
            else:
                package(
                    run_dir, args.prefix, out_dir, keep_shards=args.keep_shards
                )
        signal.signal(signal.SIGTERM, prev_sigterm)
    if not hard_stopped and not stop.signal_num and rc != 0:
        sys.exit(rc if rc > 0 else 1)


if __name__ == "__main__":
    main()
