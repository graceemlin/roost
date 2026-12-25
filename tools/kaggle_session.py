"""Runs one time-boxed Kaggle training session and packages resumable state.

Kaggle notebooks give ~30 free GPU-hours/week (2x T4) in sessions of at most
12 hours. This helper chains sessions:

  1. Restore: finds the newest ``roost_state.tar.gz`` under ``--input-root``
     (attach the previous run's notebook output as an input) and unpacks it
     into the repo. With no prior state, training is seeded from
     ``seeds/seed_gen0006.pth``.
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
import json
import os
import pathlib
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
DEFAULT_SEED = REPO_ROOT / "seeds" / "seed_gen0006.pth"
DEFAULT_SEED_GEN = 6
# Replay shards kept in the tarball (largest curriculum window is 16 gens).
KEEP_SHARDS = 16


def log(msg: str) -> None:
    """Prints a timestamped log line immediately."""
    print(f"[kaggle_session {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _tarball_gen(path: pathlib.Path) -> int:
    """Returns ``completed_gen`` recorded inside a state tarball (or -1)."""
    try:
        with tarfile.open(path, "r:gz") as tar:
            for member in tar.getmembers():
                if member.name.endswith("state.json"):
                    fobj = tar.extractfile(member)
                    if fobj is not None:
                        return int(json.load(fobj)["completed_gen"])
    except (OSError, tarfile.TarError, KeyError, ValueError):
        return -1
    return -1


def restore(input_root: pathlib.Path, run_dir: pathlib.Path) -> bool:
    """Unpacks the most advanced prior state tarball found under input_root.

    Returns:
        True if prior state was restored.
    """
    if (run_dir / "state.json").exists():
        log(f"State already present in {run_dir}; skipping restore.")
        return True
    candidates = (
        sorted(input_root.rglob(STATE_TARBALL)) if input_root.exists() else []
    )
    if not candidates:
        log(f"No {STATE_TARBALL} under {input_root}; starting from seed.")
        return False
    best = max(candidates, key=_tarball_gen)
    log(f"Restoring gen {_tarball_gen(best)} from {best}")
    with tarfile.open(best, "r:gz") as tar:
        try:
            tar.extractall(REPO_ROOT, filter="data")
        except TypeError:  # Python without extraction filters.
            tar.extractall(REPO_ROOT)
    return (run_dir / "state.json").exists()


def train(
    run_dir: pathlib.Path,
    prefix: str,
    hours: float,
    hard_hours: float,
    restored: bool,
    extra: list[str],
) -> int:
    """Runs train_loop.py under a soft and a hard time budget."""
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
    if not restored:
        cmd += ["--init-pth", str(DEFAULT_SEED), "--init-gen"]
        cmd += [str(DEFAULT_SEED_GEN)]
    cmd += extra
    log("Launching: " + " ".join(cmd))
    run_dir.mkdir(parents=True, exist_ok=True)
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
            log("Hard time limit reached; terminating trainer.")
            # Whole group: includes generate_data_pcr / train_net children.
            os.killpg(proc.pid, signal.SIGTERM)

        watchdog = threading.Timer(hard_hours * 3600.0, _hard_stop)
        watchdog.daemon = True
        watchdog.start()
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                logf.write(line)
                logf.flush()
            try:
                return proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
                return proc.wait()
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
    # Keep milestone checkpoints too (every 5th generation).
    members += sorted(CKPT_DIR.glob(f"{prefix}_gen*[05].pt*"))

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


def main() -> None:
    """Restores, trains for a time budget, and packages state."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-root", default="/kaggle/input")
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
    args = parser.parse_args()

    run_dir = pathlib.Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = REPO_ROOT / run_dir
    out_dir = pathlib.Path(args.output_dir)
    try:
        if not args.package_only:
            restored = restore(pathlib.Path(args.input_root), run_dir)
            rc = train(
                run_dir,
                args.prefix,
                args.hours,
                args.hard_hours,
                restored,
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


if __name__ == "__main__":
    main()
