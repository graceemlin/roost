"""Resumable indefinite Environmental Go PCR self-play & training loop.

Portable version of the local weekend orchestrator, intended for rented
GPU or many-core machines. Each generation:

  1. Runs ``roost generate_data_pcr`` self-play (optionally several processes
     in parallel) until ``target_games`` complete SGFs exist.
  2. Converts SGFs into an atomic NumPy shard via ``generate_data.py``.
  3. Audits shard health (B win rate, pass / coupon prior mass, score).
  4. Builds a sliding replay window over the most recent shards.
  5. Trains with ``train_net.py`` and promotes the best-validation epoch to
     ``checkpoints/<prefix>_genNNNN``, ``<prefix>_latest`` and ``envgo_0``.

State lives in ``<run-dir>/state.json`` so the loop resumes after restarts.
A fresh run starts from random Gen 0 weights by default, or can be seeded from
an existing ``.pth`` state dict (``--init-pth``); its TorchScript ``.pt`` is
re-exported with the local PyTorch so the C++ engine can always load it.

Example:
    python3 tools/train_loop.py --run-dir runs/gpu \
        --games-scale 4 --selfplay-procs 2
"""

import argparse
import contextlib
import dataclasses
import json
import math
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import time
import types
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
CKPT_DIR = REPO_ROOT / "checkpoints"
ROOST_BIN = REPO_ROOT / "cpp" / "build-release" / "roost"

ARCH = "v1"
# Keep VALID_ARCHES in sync with net.py and train_net.py.
VALID_ARCHES: tuple[str, ...] = ("v1", "v2")
CHANNELS = 48
NUM_BLOCKS = 4
BATCH_SIZE = 256
LAMBDA_SCORE = 0.5
# Bounds on-disk shard retention so indefinite runs never fill the disk.
MAX_KEPT_SHARDS = 24
_COMPLETE_SGF_MIN_BYTES = 20
_SHUTDOWN_TIMEOUT_SEC = 10
_PROGRESS_LOG_EVERY = 40

_VAL_RE = re.compile(
    r"val epoch (\d+): total=([0-9.eE+-]+) policy=([0-9.eE+-]+) "
    r"win=([0-9.eE+-]+) score=([0-9.eE+-]+)"
)


@dataclasses.dataclass(frozen=True)
class GenSchedule:
    """Curriculum hyperparameters for a single training generation."""

    target_games: int
    pcr_small: int
    pcr_big: int
    min_playouts: int
    min_pass_stones: int
    window_gens: int
    lr: float
    epochs: int
    samples_per_epoch: int


@dataclasses.dataclass(frozen=True)
class RunConfig:
    """Machine / run level settings resolved from the command line."""

    run_dir: pathlib.Path
    ckpt_prefix: str
    threads: int
    selfplay_procs: int
    games_scale: float
    cpu_workers: int
    max_window_bytes: int
    promote_envgo: bool = True
    gpus: int = 0
    arch: str = ARCH
    channels: int = CHANNELS
    num_blocks: int = NUM_BLOCKS
    amp: bool = False
    fp16_selfplay: bool = False
    weight_decay: float | None = None
    max_grad_norm: float | None = None
    with_ownership: bool = False

    @property
    def shards_dir(self) -> pathlib.Path:
        """Directory holding per-generation NumPy shards."""
        return self.run_dir / "shards"

    @property
    def window_dir(self) -> pathlib.Path:
        """Directory of symlinks forming the current replay window."""
        return self.run_dir / "window"

    @property
    def sgf_root(self) -> pathlib.Path:
        """Root directory for per-generation self-play SGFs."""
        return self.run_dir / "sgf"

    @property
    def tmp_ckpt_dir(self) -> pathlib.Path:
        """Scratch directory for per-epoch training checkpoints."""
        return self.run_dir / "tmp_ckpt"

    @property
    def state_path(self) -> pathlib.Path:
        """Resumable orchestrator state JSON path."""
        return self.run_dir / "state.json"

    @property
    def metrics_path(self) -> pathlib.Path:
        """Append-only per-generation metrics JSONL path."""
        return self.run_dir / "metrics.jsonl"

    @property
    def logs_dir(self) -> pathlib.Path:
        """Directory for per-generation self-play and training logs."""
        return self.run_dir / "logs"


def schedule_for_gen(
    gen: int, games_scale: float = 1.0, arch_start_gen: int = 0
) -> GenSchedule:
    """Returns the curriculum schedule for 1-indexed generation ``gen``.

    Args:
        gen: 1-indexed generation number.
        games_scale: Multiplier on games per generation (and proportionally
            on training samples per epoch, keeping sample reuse constant).
        arch_start_gen: Generation at which the current architecture was
            warm-started (0 if unchanged from Gen 0). Keeps lr >= 2.5e-4 for
            30 generations after an upgrade so the wider net adapts cleanly.

    Returns:
        The generation's ``GenSchedule``.
    """
    if gen <= 10:
        base = GenSchedule(160, 20, 100, 80, 40, 4, 1e-3, 2, 350)
    elif gen <= 35:
        base = GenSchedule(220, 24, 140, 120, 32, 8, 5e-4, 2, 450)
    elif gen <= 80:
        base = GenSchedule(260, 32, 180, 150, 24, 12, 2.5e-4, 2, 500)
    else:
        base = GenSchedule(300, 32, 220, 180, 16, 16, 1e-4, 2, 600)
    lr = base.lr
    if arch_start_gen > 0 and 1 <= gen - arch_start_gen <= 30:
        lr = max(lr, 2.5e-4)
    return dataclasses.replace(
        base,
        lr=lr,
        target_games=max(1, round(base.target_games * games_scale)),
        samples_per_epoch=max(1, round(base.samples_per_epoch * games_scale)),
    )


def log(msg: str) -> None:
    """Prints a timestamped log line immediately."""
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _is_complete_sgf(path: pathlib.Path) -> bool:
    """Returns True if an SGF file exists, is non-empty, and ends with ')'."""
    try:
        size = path.stat().st_size
        if size < _COMPLETE_SGF_MIN_BYTES:
            return False
        with path.open("rb") as fin:
            fin.seek(max(0, size - 8))
            tail = fin.read(8).strip()
        return tail.endswith(b")")
    except OSError:
        return False


def _count_complete_sgfs(sgf_dir: pathlib.Path) -> int:
    """Counts completed SGF files anywhere under ``sgf_dir``."""
    if not sgf_dir.exists():
        return 0
    return sum(1 for p in sgf_dir.rglob("*.sgf") if _is_complete_sgf(p))


def _atomic_copy(src: pathlib.Path, dst: pathlib.Path) -> None:
    """Atomically copies ``src`` to ``dst`` via temp file + os.replace."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _audit_shard(shard_path: pathlib.Path) -> dict[str, Any]:
    """Computes quick health telemetry (B win rate, offboard split, pass).

    Raises:
        ValueError: If the shard is empty or contains no training examples.
    """
    if not shard_path.exists() or shard_path.stat().st_size == 0:
        raise ValueError(f"Shard {shard_path} is empty (0 bytes).")
    wins: list[float] = []
    pos_offb_wins: list[float] = []
    neg_offb_wins: list[float] = []
    pass_ps: list[np.ndarray] = []
    coupon_ps: list[np.ndarray] = []
    scores: list[float] = []
    with shard_path.open("rb") as fin:
        while fin.peek(1):
            try:
                states = np.load(fin, allow_pickle=False)
                pol = np.load(fin, allow_pickle=False)
                w = np.load(fin, allow_pickle=False)
                sc = np.load(fin, allow_pickle=False)
            except EOFError:
                break
            if len(w) == 0:
                continue
            win_val = float(w[0])
            wins.append(win_val)
            scores.append(float(sc[0]))
            pass_ps.append(pol[:, 81])
            coupon_ps.append(pol[:, 82])
            if states.ndim == 4 and states.shape[1] > 8:
                # Plane 8 is clip((coupon_score_diff - komi) / 20, -3, 3).
                offb = float(states[-1, 8, 0, 0]) * 20.0
                if offb > 0.25:
                    pos_offb_wins.append(win_val)
                elif offb < -0.25:
                    neg_offb_wins.append(win_val)
    if not wins:
        raise ValueError(f"Shard {shard_path} contains no training examples.")
    wins_arr = np.array(wins, dtype=np.float32)
    pos_rate = (
        round(float(np.mean(np.array(pos_offb_wins) > 0.0)), 4)
        if pos_offb_wins
        else None
    )
    neg_rate = (
        round(float(np.mean(np.array(neg_offb_wins) > 0.0)), 4)
        if neg_offb_wins
        else None
    )
    return {
        "b_win_rate": round(float(np.mean(wins_arr > 0.0)), 4),
        "b_win_pos_offb": pos_rate,
        "b_win_neg_offb": neg_rate,
        "mean_pass_p": round(float(np.concatenate(pass_ps).mean()), 4),
        "mean_coupon_p": round(float(np.concatenate(coupon_ps).mean()), 4),
        "mean_score_norm": round(float(np.mean(scores)), 4),
    }


def _arch_rank(arch: str) -> int:
    """Returns ordinal upgrade rank for a model architecture identifier."""
    return 2 if arch == "v2" else 1


def _arch_tag(arch: str, num_blocks: int, channels: int) -> str:
    """Builds the checkpoint filename suffix tag for an upgraded arch."""
    if arch == ARCH:
        return f"b{num_blocks}c{channels}"
    return f"{arch}_b{num_blocks}c{channels}"


# Keep companion .own.npy naming in sync with
# generate_data.ownership_path_for and tools/kaggle_session.py.
def _own_path_for(shard_path: pathlib.Path) -> pathlib.Path:
    """Returns companion ``.own.npy`` path for ``shard_path``."""
    if shard_path.name.endswith(".npy.tmp"):
        stem = shard_path.name[: -len(".npy.tmp")]
        return shard_path.with_name(f"{stem}.own.npy.tmp")
    if shard_path.suffix == ".npy":
        return shard_path.with_suffix(".own.npy")
    return shard_path.with_name(f"{shard_path.name}.own.npy")


def checkpoint_arch_spec(pth_path: pathlib.Path) -> tuple[str, int, int] | None:
    """Infers ``(arch, channels, num_blocks)`` from a ``.pth`` state dict."""
    if not pth_path.exists():
        return None
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    try:
        import torch  # noqa: PLC0415

        import net  # noqa: PLC0415

        state_dict = torch.load(pth_path, map_location="cpu", weights_only=True)
        if not isinstance(state_dict, dict):
            return None
        return net.infer_arch_spec(state_dict)
    except Exception:  # noqa: BLE001
        return None


def _save_checkpoint_pair(
    torch_mod: Any,
    model: Any,
    out_pth: pathlib.Path,
    out_pt: pathlib.Path,
) -> None:
    """Saves a model state dict and TorchScript pair atomically."""
    out_pth.parent.mkdir(parents=True, exist_ok=True)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    tmp_pth = out_pth.with_name(out_pth.name + ".tmp")
    tmp_pt = out_pt.with_name(out_pt.name + ".tmp")
    try:
        torch_mod.save(model.state_dict(), tmp_pth)
        torch_mod.jit.script(model).save(str(tmp_pt))
        os.replace(tmp_pth, out_pth)
        os.replace(tmp_pt, out_pt)
    finally:
        tmp_pth.unlink(missing_ok=True)
        tmp_pt.unlink(missing_ok=True)


def _validate_seed_arch_spec(
    init_pth: pathlib.Path,
    seed_spec: tuple[str, int, int],
    target_spec: tuple[str, int, int],
) -> None:
    """Checks that a seed checkpoint matches the requested arch tuple."""
    if seed_spec == target_spec:
        return
    seed_arch, seed_channels, seed_blocks = seed_spec
    req_arch, req_channels, req_blocks = target_spec
    raise ValueError(
        f"Seed checkpoint {init_pth} has architecture {seed_arch!r} "
        f"({seed_blocks}x{seed_channels}), not requested --arch {req_arch!r} "
        f"({req_blocks}x{req_channels}). Move the seed checkpoint or pass "
        f"--arch {seed_arch} --channels {seed_channels} "
        f"--num-blocks {seed_blocks}."
    )


def export_seed_checkpoint(
    init_pth: pathlib.Path,
    out_pth: pathlib.Path,
    out_pt: pathlib.Path,
    channels: int = CHANNELS,
    num_blocks: int = NUM_BLOCKS,
    arch: str = ARCH,
) -> None:
    """Copies a seed ``.pth`` and re-exports TorchScript with local PyTorch.

    Re-exporting avoids TorchScript format mismatches when the seed was
    produced by a different PyTorch version than the rented machine's.

    Args:
        init_pth: Source state-dict checkpoint.
        out_pth: Destination state-dict path.
        out_pt: Destination TorchScript path.
        channels: ResNet filter width.
        num_blocks: Number of residual blocks.
        arch: Model architecture version (``"v1"`` or ``"v2"``).
    """
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import torch  # noqa: PLC0415

    import macros  # noqa: PLC0415
    import net  # noqa: PLC0415

    state_dict = torch.load(init_pth, map_location="cpu", weights_only=True)
    seed_spec = net.infer_arch_spec(state_dict)
    _validate_seed_arch_spec(init_pth, seed_spec, (arch, channels, num_blocks))
    model = net.build_net(arch, macros.BOARD_SIZE, channels, num_blocks)
    model.load_state_dict(state_dict)
    model.eval()
    _save_checkpoint_pair(torch, model, out_pth, out_pt)


def init_fresh_checkpoint(
    out_pth: pathlib.Path,
    out_pt: pathlib.Path,
    seed: int = 42,
    channels: int = CHANNELS,
    num_blocks: int = NUM_BLOCKS,
    arch: str = ARCH,
) -> None:
    """Initializes a fresh random ResNet and exports ``.pth`` and ``.pt``.

    Args:
        out_pth: Destination state-dict path.
        out_pt: Destination TorchScript path.
        seed: PyTorch RNG seed for reproducible fresh initialization.
        channels: ResNet filter width.
        num_blocks: Number of residual blocks.
        arch: Model architecture version (``"v1"`` or ``"v2"``).
    """
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import torch  # noqa: PLC0415

    import macros  # noqa: PLC0415
    import net  # noqa: PLC0415

    torch.manual_seed(seed)
    model = net.build_net(arch, macros.BOARD_SIZE, channels, num_blocks)
    model.eval()
    _save_checkpoint_pair(torch, model, out_pth, out_pt)


def load_state(
    cfg: RunConfig, init_pth: pathlib.Path | None, init_gen: int
) -> dict[str, Any]:
    """Loads resumable state, or initializes from a seed or fresh Gen 0 net."""
    if cfg.state_path.exists():
        state: dict[str, Any] = json.loads(
            cfg.state_path.read_text(encoding="utf-8")
        )
        # Restored on another machine/path: relocate into this CKPT_DIR.
        for key in ("latest_pt", "latest_pth"):
            path = pathlib.Path(state[key])
            if not path.exists() and (CKPT_DIR / path.name).exists():
                state[key] = str(CKPT_DIR / path.name)
        if "unaugmented_since_gen" not in state:
            state["unaugmented_since_gen"] = (
                int(state.get("completed_gen", 0)) + 1
            )
        if "arch" not in state:
            state["arch"] = ARCH
        return state
    if init_pth is None:
        default = CKPT_DIR / f"{cfg.ckpt_prefix}_gen{init_gen:04d}.pth"
        if default.exists():
            init_pth = default
        elif init_gen == 0:
            seed_pth = CKPT_DIR / f"{cfg.ckpt_prefix}_gen0000.pth"
            seed_pt = CKPT_DIR / f"{cfg.ckpt_prefix}_gen0000.pt"
            init_fresh_checkpoint(
                seed_pth,
                seed_pt,
                channels=cfg.channels,
                num_blocks=cfg.num_blocks,
                arch=cfg.arch,
            )
            log(
                f"Initialized fresh random {cfg.arch} "
                f"{cfg.num_blocks}x{cfg.channels} Gen 0 model -> {seed_pt}"
            )
            return {
                "completed_gen": 0,
                "total_games": 0,
                "latest_pt": str(seed_pt),
                "latest_pth": str(seed_pth),
                "arch": cfg.arch,
                "channels": cfg.channels,
                "num_blocks": cfg.num_blocks,
                "unaugmented_since_gen": 0,
                "started_at": time.time(),
            }
        else:
            raise FileNotFoundError(
                f"No {cfg.state_path} and no --init-pth; expected {default}."
            )
    seed_spec = checkpoint_arch_spec(init_pth)
    if seed_spec is not None:
        _validate_seed_arch_spec(
            init_pth, seed_spec, (cfg.arch, cfg.channels, cfg.num_blocks)
        )
    seed_pth = CKPT_DIR / f"{cfg.ckpt_prefix}_gen{init_gen:04d}.pth"
    seed_pt = CKPT_DIR / f"{cfg.ckpt_prefix}_gen{init_gen:04d}.pt"
    tmp_pth = seed_pth.with_name(seed_pth.name + ".seed")
    try:
        shutil.copy2(init_pth, tmp_pth)
        export_seed_checkpoint(
            tmp_pth,
            seed_pth,
            seed_pt,
            channels=cfg.channels,
            num_blocks=cfg.num_blocks,
            arch=cfg.arch,
        )
    finally:
        tmp_pth.unlink(missing_ok=True)
    log(
        f"Seeded gen {init_gen} ({cfg.arch} {cfg.num_blocks}x{cfg.channels}) "
        f"from {init_pth} -> {seed_pt}"
    )
    return {
        "completed_gen": init_gen,
        "total_games": 0,
        "latest_pt": str(seed_pt),
        "latest_pth": str(seed_pth),
        "arch": cfg.arch,
        "channels": cfg.channels,
        "num_blocks": cfg.num_blocks,
        "unaugmented_since_gen": 0,
        "started_at": time.time(),
    }


def save_state(cfg: RunConfig, state: dict[str, Any]) -> None:
    """Atomically persists orchestrator state JSON."""
    cfg.state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cfg.state_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, cfg.state_path)


def _find_rollback_checkpoint(
    cfg: RunConfig, state: dict[str, Any], first_bad: int
) -> dict[str, Any] | None:
    """Finds the newest matching-arch milestone before ``first_bad - 1``.

    Checkpoint ``g - 1`` generates gen ``g`` data, so checkpoint
    ``first_bad - 1`` produced the first bad shard. Rollback starts at
    ``first_bad - 2``.
    """
    target_spec = (cfg.arch, cfg.channels, cfg.num_blocks)
    arch_start = int(state.get("arch_start_gen", 0))
    for gen in range(first_bad - 2, -1, -1):
        candidates = [
            (
                CKPT_DIR / f"{cfg.ckpt_prefix}_gen{gen:04d}.pt",
                CKPT_DIR / f"{cfg.ckpt_prefix}_gen{gen:04d}.pth",
            )
        ]
        if arch_start > 0 and gen == arch_start:
            tag = _arch_tag(cfg.arch, cfg.num_blocks, cfg.channels)
            candidates.insert(
                0,
                (
                    CKPT_DIR / f"{cfg.ckpt_prefix}_gen{gen:04d}_{tag}.pt",
                    CKPT_DIR / f"{cfg.ckpt_prefix}_gen{gen:04d}_{tag}.pth",
                ),
            )
        for pt, pth in candidates:
            if not (pt.exists() and pth.exists()):
                continue
            spec = checkpoint_arch_spec(pth)
            if spec is not None and spec != target_spec:
                continue
            return {"gen": gen, "pt": str(pt), "pth": str(pth)}
    return None


def detect_collapse(
    cfg: RunConfig,
    state: dict[str, Any],
    patience: int,
    min_bwin: float,
) -> dict[str, Any] | None:
    """Returns collapse details if B_win stayed one-sided for ``patience`` gens.

    A healthy self-play run with komi sampled around zero keeps the Black win
    rate well inside ``[min_bwin, 1 - min_bwin]``. A sustained streak outside
    that band means one color has stopped contesting games (e.g. the Gen ~100
    "Black passes, White fills the board" collapse) and further training only
    reinforces it. Only generations after the last cleared collapse count.
    """
    if patience <= 0 or not cfg.metrics_path.exists():
        return None
    floor_gen = int(state.get("collapse_cleared_at_gen", -1))
    records = []
    for line in cfg.metrics_path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if int(rec.get("gen", -1)) > floor_gen and "b_win_rate" in rec:
            records.append(rec)
    if len(records) < patience:
        return None
    tail = records[-patience:]
    max_bwin = 1.0 - min_bwin
    if any(min_bwin <= float(r["b_win_rate"]) <= max_bwin for r in tail):
        return None
    first_bad = int(tail[0]["gen"])
    rollback = _find_rollback_checkpoint(cfg, state, first_bad)
    return {
        "detected_at_gen": int(tail[-1]["gen"]),
        "first_bad_gen": first_bad,
        "b_win_rates": [float(r["b_win_rate"]) for r in tail],
        "rollback": rollback,
    }


def quarantine_collapsed_shards(cfg: RunConfig, first_bad_gen: int) -> int:
    """Moves shards from ``first_bad_gen`` onward out of the replay window.

    Returns:
        Number of shard files moved to ``shards/quarantined``.
    """
    if not cfg.shards_dir.exists():
        return 0
    quarantine_dir = cfg.shards_dir / "quarantined"
    moved = 0
    for shard in sorted(cfg.shards_dir.glob("gen_*.npy")):
        match = re.fullmatch(r"gen_(\d+)\.npy", shard.name)
        if match and int(match.group(1)) >= first_bad_gen:
            quarantine_dir.mkdir(parents=True, exist_ok=True)
            shard.rename(quarantine_dir / shard.name)
            own_path = _own_path_for(shard)
            if own_path.exists():
                own_path.rename(quarantine_dir / own_path.name)
            moved += 1
    return moved


def quarantine_collapsed_checkpoints(cfg: RunConfig, first_bad_gen: int) -> int:
    """Moves bad checkpoints from ``first_bad_gen - 1`` onward to quarantine.

    Checkpoint ``first_bad_gen - 1`` produced the first collapsed shard, so
    quarantine starts there (keeping Gen 0 seed checkpoints untouched).

    Returns:
        Number of checkpoint files moved to ``checkpoints/quarantined``.
    """
    if not CKPT_DIR.exists():
        return 0
    min_bad_ckpt = max(1, first_bad_gen - 1)
    quarantine_dir = CKPT_DIR / "quarantined"
    pattern = re.compile(
        rf"{re.escape(cfg.ckpt_prefix)}_gen(\d+)"
        r"(?:_(?:v\d+_)?b\d+c\d+)?\.(?:pt|pth)$"
    )
    moved = 0
    for ckpt in sorted(CKPT_DIR.iterdir()):
        if not ckpt.is_file():
            continue
        match = pattern.fullmatch(ckpt.name)
        if match and int(match.group(1)) >= min_bad_ckpt:
            quarantine_dir.mkdir(parents=True, exist_ok=True)
            ckpt.rename(quarantine_dir / ckpt.name)
            moved += 1
    return moved


def _stop_procs(procs: list[subprocess.Popen[Any]]) -> None:
    """Terminates child processes, escalating to SIGKILL if needed."""
    for proc in procs:
        if proc.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                proc.send_signal(signal.SIGTERM)
    for proc in procs:
        try:
            proc.wait(timeout=_SHUTDOWN_TIMEOUT_SEC)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            proc.wait()


def _log_file_tail(label: str, path: pathlib.Path, max_lines: int = 50) -> None:
    """Logs the final lines of a subprocess log file when present."""
    if not path.exists():
        return
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return
    lines = text.splitlines()[-max_lines:]
    if not lines:
        return
    log(f"{label} log tail ({path}, last {len(lines)} line(s)):")
    for line in lines:
        log(f"  {line}")


def _selfplay_quota(target_games: int, selfplay_procs: int) -> int:
    """Returns the exact game quota for each self-play worker process."""
    return max(1, math.ceil(target_games / max(1, selfplay_procs)))


def _flatten_sgfs(sgf_dir: pathlib.Path, selfplay_procs: int) -> int:
    """Moves completed per-process SGF files into ``sgf_dir``."""
    kept = 0
    for k in range(selfplay_procs):
        sub = sgf_dir / f"p{k}"
        for sgf_path in list(sub.glob("*.sgf")):
            if _is_complete_sgf(sgf_path):
                sgf_path.rename(sgf_dir / f"p{k}_{sgf_path.name}")
                kept += 1
        shutil.rmtree(sub, ignore_errors=True)
    return kept


def _wait_for_selfplay(
    procs: list[subprocess.Popen[bytes]],
    log_paths: list[pathlib.Path],
    sgf_dir: pathlib.Path,
    target_games: int,
    t0: float,
) -> None:
    """Polls self-play workers until all exit and reports progress."""
    last_log_count = 0
    while True:
        failed = [
            (k, p.returncode)
            for k, p in enumerate(procs)
            if p.poll() not in (None, 0)
        ]
        if failed:
            for k, _ in failed:
                _log_file_tail(f"generate_data_pcr p{k}", log_paths[k])
            count = _count_complete_sgfs(sgf_dir)
            raise RuntimeError(
                f"generate_data_pcr failed (rc={failed}) with "
                f"{count}/{target_games} games."
            )
        if all(p.poll() is not None for p in procs):
            return
        count = _count_complete_sgfs(sgf_dir)
        if count - last_log_count >= _PROGRESS_LOG_EVERY:
            elapsed = time.monotonic() - t0
            rate = count / max(elapsed / 3600.0, 1e-6)
            log(
                f"  self-play progress: {count}/{target_games} "
                f"games ({elapsed:.0f}s, {rate:.0f} games/hr)"
            )
            last_log_count = count
        time.sleep(2.0)


def harvest_selfplay(
    cfg: RunConfig,
    model_pt: str,
    sgf_dir: pathlib.Path,
    sched: GenSchedule,
    gen: int | None = None,
) -> tuple[int, float]:
    """Runs PCR self-play with exact per-process game quotas.

    Each process writes into its own ``p<k>`` subdirectory (game indices
    restart per process). Completed files move to ``sgf_dir`` with a ``p<k>_``
    prefix so ``generate_data.py`` sees unique names.
    """
    if sgf_dir.exists():
        shutil.rmtree(sgf_dir)
    sgf_dir.mkdir(parents=True, exist_ok=True)
    cfg.logs_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"

    per_proc_games = _selfplay_quota(sched.target_games, cfg.selfplay_procs)
    log_tag = f"gen{gen:04d}" if gen is not None else sgf_dir.name

    t0 = time.monotonic()
    procs: list[subprocess.Popen[bytes]] = []
    log_paths: list[pathlib.Path] = []
    try:
        for k in range(cfg.selfplay_procs):
            sub = sgf_dir / f"p{k}"
            sub.mkdir(parents=True, exist_ok=True)
            cmd = [
                str(ROOST_BIN),
                "generate_data_pcr",
                model_pt,
                str(per_proc_games),
                str(cfg.threads),
                str(sched.pcr_small),
                str(sched.pcr_big),
                str(sub),
                "--min-pass-stones",
                str(sched.min_pass_stones),
            ]
            if cfg.fp16_selfplay:
                cmd.append("--fp16")
            proc_env = dict(env)
            if cfg.gpus > 0:
                proc_env["CUDA_VISIBLE_DEVICES"] = str(k % cfg.gpus)
            log_path = cfg.logs_dir / f"selfplay_{log_tag}_p{k}.log"
            log_paths.append(log_path)
            with log_path.open("wb") as err_file:
                procs.append(
                    subprocess.Popen(
                        cmd,
                        cwd=str(REPO_ROOT),
                        env=proc_env,
                        stdout=subprocess.DEVNULL,
                        stderr=err_file,
                    )
                )
        _wait_for_selfplay(procs, log_paths, sgf_dir, sched.target_games, t0)
    finally:
        _stop_procs(procs)

    kept = _flatten_sgfs(sgf_dir, cfg.selfplay_procs)
    if kept < sched.target_games:
        for k, log_path in enumerate(log_paths):
            _log_file_tail(f"generate_data_pcr p{k}", log_path)
        raise RuntimeError(
            f"generate_data_pcr exited with {kept}/{sched.target_games} "
            "complete SGFs."
        )
    return kept, time.monotonic() - t0


def _shard_gen(path: pathlib.Path) -> int | None:
    """Extracts integer generation from a ``gen_NNNN.npy`` shard filename."""
    match = re.fullmatch(r"gen_(\d+)\.npy", path.name)
    return int(match.group(1)) if match else None


def build_replay_window(
    cfg: RunConfig,
    window_gens: int,
    unaugmented_since_gen: int = 0,
) -> tuple[int, float]:
    """Updates the symlink replay window, prunes shards, sets include prob."""
    cfg.shards_dir.mkdir(parents=True, exist_ok=True)
    if cfg.window_dir.exists():
        shutil.rmtree(cfg.window_dir)
    cfg.window_dir.mkdir(parents=True, exist_ok=True)

    shards = sorted(
        p
        for p in cfg.shards_dir.glob("gen_*.npy")
        if not p.name.endswith(".own.npy")
    )
    if len(shards) > MAX_KEPT_SHARDS:
        for stale in shards[:-MAX_KEPT_SHARDS]:
            _own_path_for(stale).unlink(missing_ok=True)
            stale.unlink(missing_ok=True)
        shards = shards[-MAX_KEPT_SHARDS:]

    selected = shards[-window_gens:]
    total_bytes = 0
    for shard in selected:
        size = shard.stat().st_size
        shard_gen = _shard_gen(shard)
        if (
            unaugmented_since_gen > 0
            and shard_gen is not None
            and shard_gen < unaugmented_since_gen
        ):
            size = (size + 7) // 8
        total_bytes += size
        (cfg.window_dir / shard.name).symlink_to(shard.resolve())
        own_path = _own_path_for(shard)
        if own_path.exists():
            (cfg.window_dir / own_path.name).symlink_to(own_path.resolve())
    include_prob = (
        1.0
        if total_bytes <= cfg.max_window_bytes
        else max(0.15, round(cfg.max_window_bytes / total_bytes, 4))
    )
    return len(selected), include_prob


def _stream_command_to_log(
    cmd: list[str], env: dict[str, str], log_path: pathlib.Path
) -> tuple[list[str], float]:
    """Runs a subprocess, saves combined output, and logs tail on error."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    output_lines: list[str] = []
    with log_path.open("w", encoding="utf-8") as logf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    logf.write(line)
                    logf.flush()
                    output_lines.append(line)
            rc = proc.wait()
        finally:
            if proc.poll() is None:
                _stop_procs([proc])
    elapsed = time.monotonic() - t0
    if rc != 0:
        tail = [line.rstrip("\n") for line in output_lines[-50:]]
        if tail:
            log(f"train_net.py failed (rc={rc}); last {len(tail)} line(s):")
            for line in tail:
                log(f"  {line}")
        raise subprocess.CalledProcessError(
            rc, cmd, output="".join(output_lines)
        )
    return output_lines, elapsed


def _parse_val_metrics(output_lines: list[str]) -> tuple[int, dict[str, float]]:
    """Extracts the lowest-loss finite validation epoch from train output.

    Raises:
        RuntimeError: If no epoch reported finite validation metrics.
    """
    best_epoch: int | None = None
    best_metrics: dict[str, float] = {}
    for line in output_lines:
        match = _VAL_RE.search(line)
        if not match:
            continue
        ep = int(match.group(1))
        metrics = {
            "val_total": float(match.group(2)),
            "val_policy": float(match.group(3)),
            "val_win": float(match.group(4)),
            "val_score": float(match.group(5)),
            "best_epoch": float(ep),
        }
        if not all(math.isfinite(val) for val in metrics.values()):
            continue
        if not best_metrics or metrics["val_total"] < best_metrics["val_total"]:
            best_epoch = ep
            best_metrics = metrics
    if best_epoch is None or not best_metrics:
        raise RuntimeError(
            "train_net.py produced no finite validation metrics."
        )
    return best_epoch, best_metrics


def _run_train_net(
    cfg: RunConfig,
    prefix: pathlib.Path,
    prev_pth: str | None,
    epochs: int,
    lr: float,
    samples_per_epoch: int,
    include_prob: float,
    seed: int,
    log_path: pathlib.Path | None = None,
    legacy_before_gen: int = 0,
) -> tuple[pathlib.Path, pathlib.Path, dict[str, float], float]:
    """Runs train_net.py on ``cfg.window_dir`` and returns best-epoch paths."""
    cfg.tmp_ckpt_dir.mkdir(parents=True, exist_ok=True)
    if log_path is None:
        log_path = cfg.logs_dir / f"train_net_{prefix.name}.log"
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(cfg.cpu_workers)
    env["MKL_NUM_THREADS"] = str(cfg.cpu_workers)

    cmd = [
        sys.executable,
        "-u",
        str(REPO_ROOT / "train_net.py"),
        "--data-dir",
        str(cfg.window_dir),
        "--save-name",
        str(prefix),
        "--arch",
        cfg.arch,
        "--channels",
        str(cfg.channels),
        "--num-blocks",
        str(cfg.num_blocks),
        "--epochs",
        str(epochs),
        "--batch-size",
        str(BATCH_SIZE),
        "--lr",
        f"{lr:g}",
        "--lambda-score",
        str(LAMBDA_SCORE),
        "--samples-per-epoch",
        str(samples_per_epoch),
        "--sample-include-prob",
        str(include_prob),
        "--seed",
        str(seed),
        "--augment",
        "--log-dir",
        str(cfg.run_dir / "tb"),
    ]
    if legacy_before_gen > 0:
        cmd.extend(["--legacy-before-gen", str(legacy_before_gen)])
    if prev_pth is not None:
        cmd.extend(["--checkpoint", prev_pth])
    if cfg.amp:
        cmd.append("--amp")
    if cfg.weight_decay is not None:
        cmd.extend(["--weight-decay", f"{cfg.weight_decay:g}"])
    if cfg.max_grad_norm is not None:
        cmd.extend(["--max-grad-norm", f"{cfg.max_grad_norm:g}"])

    output_lines, elapsed = _stream_command_to_log(cmd, env, log_path)
    best_epoch, best_metrics = _parse_val_metrics(output_lines)

    best_pt = pathlib.Path(f"{prefix}{best_epoch}.pt")
    best_pth = pathlib.Path(f"{prefix}{best_epoch}.pth")
    if not best_pt.exists() or not best_pth.exists():
        raise RuntimeError(f"Expected checkpoint missing: {best_pt}")
    return best_pt, best_pth, best_metrics, elapsed


def _publish_latest_checkpoint(
    cfg: RunConfig, src_pt: pathlib.Path, src_pth: pathlib.Path
) -> None:
    """Atomically updates ``<prefix>_latest`` and optional ``envgo_0``."""
    pfx = cfg.ckpt_prefix
    _atomic_copy(src_pt, CKPT_DIR / f"{pfx}_latest.pt")
    _atomic_copy(src_pth, CKPT_DIR / f"{pfx}_latest.pth")
    if cfg.promote_envgo:
        _atomic_copy(src_pt, CKPT_DIR / "envgo_0.pt")
        _atomic_copy(src_pth, CKPT_DIR / "envgo_0.pth")


def _promote_checkpoint(
    cfg: RunConfig,
    best_pt: pathlib.Path,
    best_pth: pathlib.Path,
    out_pt: pathlib.Path,
    out_pth: pathlib.Path,
) -> None:
    """Atomically promotes a trained checkpoint to milestone/latest/envgo."""
    _atomic_copy(best_pt, out_pt)
    _atomic_copy(best_pth, out_pth)
    _publish_latest_checkpoint(cfg, out_pt, out_pth)


def train_generation(
    cfg: RunConfig,
    gen: int,
    prev_pth: str,
    sched: GenSchedule,
    include_prob: float,
    legacy_before_gen: int = 0,
) -> tuple[pathlib.Path, pathlib.Path, dict[str, float], float]:
    """Runs train_net.py on the replay window and promotes the best epoch."""
    prefix = cfg.tmp_ckpt_dir / f"gen_{gen:04d}_e"
    best_pt, best_pth, best_metrics, elapsed = _run_train_net(
        cfg=cfg,
        prefix=prefix,
        prev_pth=prev_pth,
        epochs=sched.epochs,
        lr=sched.lr,
        samples_per_epoch=sched.samples_per_epoch,
        include_prob=include_prob,
        seed=1000 + gen,
        log_path=cfg.logs_dir / f"train_net_gen{gen:04d}.log",
        legacy_before_gen=legacy_before_gen,
    )
    pfx = cfg.ckpt_prefix
    out_pt = CKPT_DIR / f"{pfx}_gen{gen:04d}.pt"
    out_pth = CKPT_DIR / f"{pfx}_gen{gen:04d}.pth"
    _promote_checkpoint(cfg, best_pt, best_pth, out_pt, out_pth)

    # Drop per-epoch scratch files; keep every 5th generation as a milestone.
    for ep in range(sched.epochs):
        pathlib.Path(f"{prefix}{ep}.pt").unlink(missing_ok=True)
        pathlib.Path(f"{prefix}{ep}.pth").unlink(missing_ok=True)
    old_gen = gen - 3
    if old_gen > 0 and old_gen % 5 != 0:
        (CKPT_DIR / f"{pfx}_gen{old_gen:04d}.pt").unlink(missing_ok=True)
        (CKPT_DIR / f"{pfx}_gen{old_gen:04d}.pth").unlink(missing_ok=True)

    return out_pt, out_pth, best_metrics, elapsed


def _expand_bn_params(
    old_sd: dict[str, Any],
    new_sd: dict[str, Any],
    prefix: str,
    old_c: int,
) -> None:
    """Copies BatchNorm2d stats for ``[:old_c]`` and sets identity for new."""
    for name, fill_val in (
        ("weight", 1.0),
        ("bias", 0.0),
        ("running_mean", 0.0),
        ("running_var", 1.0),
    ):
        key = f"{prefix}.{name}"
        tensor = new_sd[key].clone()
        tensor.fill_(fill_val)
        tensor[:old_c] = old_sd[key]
        new_sd[key] = tensor
    nb_key = f"{prefix}.num_batches_tracked"
    if nb_key in old_sd and nb_key in new_sd:
        new_sd[nb_key] = old_sd[nb_key].clone()


def _expand_conv_weights(
    old_sd: dict[str, Any],
    new_sd: dict[str, Any],
    prefix: str,
    old_out: int,
    old_in: int,
    gen: Any,
    noise_std: float = 1e-4,
) -> None:
    """Expands a Conv2d weight/bias with zero outgoing and tiny incoming."""
    import torch  # noqa: PLC0415

    w_key = f"{prefix}.weight"
    weight = torch.zeros_like(new_sd[w_key])
    if weight.shape[0] > old_out:
        noise = torch.randn(
            (weight.shape[0] - old_out, *weight.shape[1:]),
            dtype=weight.dtype,
            generator=gen,
        )
        weight[old_out:] = noise * noise_std
    weight[:old_out, :old_in] = old_sd[w_key]
    new_sd[w_key] = weight
    b_key = f"{prefix}.bias"
    if b_key in old_sd and b_key in new_sd:
        bias = torch.zeros_like(new_sd[b_key])
        bias[:old_out] = old_sd[b_key]
        new_sd[b_key] = bias


def _expand_head_mlp(
    old_sd: dict[str, Any],
    new_sd: dict[str, Any],
    head_prefix: str,
    old_c: int,
    gen: Any,
    noise_std: float = 1e-4,
) -> None:
    """Expands a value or score head (1x1 conv, BN, fc1, fc2) identically."""
    import torch  # noqa: PLC0415

    _expand_conv_weights(
        old_sd, new_sd, f"{head_prefix}_conv1", 1, old_c, gen, noise_std=0.0
    )
    _expand_bn_params(old_sd, new_sd, f"{head_prefix}_bn1", 1)

    fc1_w_key = f"{head_prefix}_fc1.weight"
    fc1_w = torch.zeros_like(new_sd[fc1_w_key])
    if fc1_w.shape[0] > old_c:
        noise = torch.randn(
            (fc1_w.shape[0] - old_c, fc1_w.shape[1]),
            dtype=fc1_w.dtype,
            generator=gen,
        )
        fc1_w[old_c:] = noise * noise_std
    fc1_w[:old_c] = old_sd[fc1_w_key]
    new_sd[fc1_w_key] = fc1_w

    fc1_b_key = f"{head_prefix}_fc1.bias"
    fc1_b = torch.zeros_like(new_sd[fc1_b_key])
    fc1_b[:old_c] = old_sd[fc1_b_key]
    new_sd[fc1_b_key] = fc1_b

    fc2_w_key = f"{head_prefix}_fc2.weight"
    fc2_w = torch.zeros_like(new_sd[fc2_w_key])
    fc2_w[:, :old_c] = old_sd[fc2_w_key]
    new_sd[fc2_w_key] = fc2_w
    fc2_b_key = f"{head_prefix}_fc2.bias"
    new_sd[fc2_b_key] = old_sd[fc2_b_key].clone()


def expand_checkpoint_net2net(
    old_pth: pathlib.Path,
    out_pth: pathlib.Path,
    out_pt: pathlib.Path,
    old_channels: int,
    old_blocks: int,
    new_channels: int,
    new_blocks: int,
    seed: int = 42,
) -> None:
    """Expands a ``.pth`` checkpoint to a larger ResNet preserving outputs.

    Copies old weights into the first ``old_channels`` channels, sets outgoing
    weights from new channels to zero, adds small random incoming weights for
    symmetry breaking, and initializes extra residual blocks with zero ``bn2``
    scale/bias so each extra block starts as an exact identity.
    """
    if new_channels < old_channels or new_blocks < old_blocks:
        raise ValueError(
            "Net2Net expansion requires non-decreasing channels and blocks."
        )
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import torch  # noqa: PLC0415

    import macros  # noqa: PLC0415
    import net  # noqa: PLC0415

    old_sd = torch.load(old_pth, map_location="cpu", weights_only=True)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = net.Net(macros.BOARD_SIZE, new_channels, new_blocks)
    new_sd = model.state_dict()

    # Stem conv + BN.
    _expand_conv_weights(
        old_sd,
        new_sd,
        "conv_block.conv1",
        old_channels,
        macros.INPUT_CHANNELS,
        gen,
    )
    _expand_bn_params(old_sd, new_sd, "conv_block.bn1", old_channels)

    # Existing residual blocks: widen while keeping [:old_channels] exact.
    for idx in range(old_blocks):
        blk = f"res_blocks.{idx}"
        _expand_conv_weights(
            old_sd, new_sd, f"{blk}.conv1", old_channels, old_channels, gen
        )
        _expand_bn_params(old_sd, new_sd, f"{blk}.bn1", old_channels)
        _expand_conv_weights(
            old_sd, new_sd, f"{blk}.conv2", old_channels, old_channels, gen
        )
        _expand_bn_params(old_sd, new_sd, f"{blk}.bn2", old_channels)

    # Extra residual blocks: zero bn2 scale/bias for exact identity at step 0.
    for idx in range(old_blocks, new_blocks):
        blk = f"res_blocks.{idx}"
        new_sd[f"{blk}.bn2.weight"] = torch.zeros_like(
            new_sd[f"{blk}.bn2.weight"]
        )
        new_sd[f"{blk}.bn2.bias"] = torch.zeros_like(new_sd[f"{blk}.bn2.bias"])

    # Value, score, and policy heads.
    _expand_head_mlp(old_sd, new_sd, "out_block.v", old_channels, gen)
    _expand_head_mlp(old_sd, new_sd, "out_block.s", old_channels, gen)
    _expand_conv_weights(
        old_sd, new_sd, "out_block.p_conv1", 2, old_channels, gen, noise_std=0.0
    )
    _expand_bn_params(old_sd, new_sd, "out_block.p_bn1", 2)
    new_sd["out_block.p_fc1.weight"] = old_sd["out_block.p_fc1.weight"].clone()
    new_sd["out_block.p_fc1.bias"] = old_sd["out_block.p_fc1.bias"].clone()

    model.load_state_dict(new_sd)
    model.eval()
    _save_checkpoint_pair(torch, model, out_pth, out_pt)


def _record_arch_upgrade(
    cfg: RunConfig,
    state: dict[str, Any],
    gen: int,
    out_pt: pathlib.Path,
    out_pth: pathlib.Path,
    method: str,
    old_spec: tuple[str, int, int],
    extra: dict[str, Any],
) -> None:
    """Updates ``state`` and appends an entry to ``arch_upgrades``."""
    old_arch_name, old_channels, old_blocks = old_spec
    state["arch"] = cfg.arch
    state["channels"] = cfg.channels
    state["num_blocks"] = cfg.num_blocks
    state["arch_start_gen"] = gen
    state["latest_pt"] = str(out_pt)
    state["latest_pth"] = str(out_pth)
    upgrades = list(state.get("arch_upgrades", []))
    upgrades.append(
        {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "at_gen": gen,
            "method": method,
            "from_arch_name": old_arch_name,
            "to_arch_name": cfg.arch,
            "from_arch": [old_channels, old_blocks],
            "to_arch": [cfg.channels, cfg.num_blocks],
            **extra,
        }
    )
    state["arch_upgrades"] = upgrades


def _try_net2net_upgrade(
    cfg: RunConfig,
    state: dict[str, Any],
    old_arch: tuple[int, int],
    latest_pth: pathlib.Path,
    old_arch_name: str = ARCH,
) -> dict[str, Any] | None:
    """Runs function-preserving Net2Net expansion; returns None on fallback."""
    if (
        cfg.channels < old_arch[0]
        or cfg.num_blocks < old_arch[1]
        or not latest_pth.exists()
    ):
        return None
    gen = int(state["completed_gen"])
    tag = f"b{cfg.num_blocks}c{cfg.channels}"
    out_pt = CKPT_DIR / f"{cfg.ckpt_prefix}_gen{gen:04d}_{tag}.pt"
    out_pth = CKPT_DIR / f"{cfg.ckpt_prefix}_gen{gen:04d}_{tag}.pth"
    cfg.tmp_ckpt_dir.mkdir(parents=True, exist_ok=True)
    tmp_pth = cfg.tmp_ckpt_dir / f"net2net_g{gen:04d}.pth"
    tmp_pt = cfg.tmp_ckpt_dir / f"net2net_g{gen:04d}.pt"
    t0 = time.monotonic()
    try:
        expand_checkpoint_net2net(
            old_pth=latest_pth,
            out_pth=tmp_pth,
            out_pt=tmp_pt,
            old_channels=old_arch[0],
            old_blocks=old_arch[1],
            new_channels=cfg.channels,
            new_blocks=cfg.num_blocks,
            seed=5000 + gen,
        )
    except Exception as exc:  # noqa: BLE001
        log(
            f"Net2Net expansion failed ({exc}); "
            "falling back to replay-shard warm-start."
        )
        tmp_pth.unlink(missing_ok=True)
        tmp_pt.unlink(missing_ok=True)
        return None
    elapsed = time.monotonic() - t0
    _promote_checkpoint(cfg, tmp_pt, tmp_pth, out_pt, out_pth)
    tmp_pth.unlink(missing_ok=True)
    tmp_pt.unlink(missing_ok=True)

    # Net2Net expansion runs only for v1 -> v1 upgrades.
    _record_arch_upgrade(
        cfg,
        state,
        gen,
        out_pt,
        out_pth,
        method="net2net",
        old_spec=(old_arch_name, old_arch[0], old_arch[1]),
        extra={"train_sec": round(elapsed, 2)},
    )
    log(
        f"Net2Net expansion ({old_arch[1]}x{old_arch[0]} -> "
        f"{cfg.num_blocks}x{cfg.channels} at gen {gen:04d}) COMPLETE in "
        f"{elapsed:.2f}s -> {out_pt}"
    )
    return state


def _resolve_old_arch_spec(
    state: dict[str, Any], latest_pth: pathlib.Path
) -> tuple[str, int, int] | None:
    """Returns ``(arch, channels, num_blocks)`` for the prior checkpoint."""
    spec = checkpoint_arch_spec(latest_pth)
    if spec is not None:
        return spec
    if "channels" in state and "num_blocks" in state:
        return (
            str(state.get("arch", ARCH)),
            int(state["channels"]),
            int(state["num_blocks"]),
        )
    return None


def warm_start_architecture(
    cfg: RunConfig,
    state: dict[str, Any],
    epochs: int = 6,
    lr: float = 1e-3,
    samples_per_epoch: int | None = None,
    allow_arch_downgrade: bool = False,
) -> dict[str, Any]:
    """Expands or warm-starts a resized network when architecture changes.

    When channels and blocks only grow within ``v1``, applies
    function-preserving Net2Net weight expansion from the latest ``.pth``
    checkpoint. Falls back to supervised warm-start on kept replay shards when
    switching model architecture, shrinking, or when weight expansion fails.
    """
    target_spec = (cfg.arch, cfg.channels, cfg.num_blocks)
    latest_pth = pathlib.Path(state["latest_pth"])
    old_spec = _resolve_old_arch_spec(state, latest_pth)
    if old_spec is None or old_spec == target_spec:
        state["arch"] = cfg.arch
        state["channels"] = cfg.channels
        state["num_blocks"] = cfg.num_blocks
        return state
    old_arch_name, old_channels, old_blocks = old_spec
    is_downgrade = (
        cfg.channels < old_channels
        or cfg.num_blocks < old_blocks
        or _arch_rank(cfg.arch) < _arch_rank(old_arch_name)
    )
    if is_downgrade and not allow_arch_downgrade:
        raise RuntimeError(
            f"Refusing architecture downgrade from {old_arch_name} "
            f"{old_blocks}x{old_channels} to {cfg.arch} "
            f"{cfg.num_blocks}x{cfg.channels}; pass --allow-arch-downgrade "
            "to allow shrinking or reverting architecture."
        )

    if old_arch_name == cfg.arch == ARCH:
        expanded = _try_net2net_upgrade(
            cfg,
            state,
            (old_channels, old_blocks),
            latest_pth,
            old_arch_name=old_arch_name,
        )
        if expanded is not None:
            return expanded

    gen = int(state["completed_gen"])
    legacy_before = int(state.get("unaugmented_since_gen", 0))
    win_count, inc_prob = build_replay_window(
        cfg, MAX_KEPT_SHARDS, unaugmented_since_gen=legacy_before
    )
    if win_count == 0:
        raise RuntimeError(
            f"Cannot upgrade architecture from {old_arch_name} "
            f"{old_blocks}x{old_channels} to {cfg.arch} "
            f"{cfg.num_blocks}x{cfg.channels}: no shards in {cfg.shards_dir}. "
            "Attach prior shards or start a fresh --run-dir."
        )
    spe = (
        samples_per_epoch
        if samples_per_epoch is not None
        else max(1, round(600 * cfg.games_scale))
    )
    log(
        f"Architecture change detected ({old_arch_name} "
        f"{old_blocks}x{old_channels} -> {cfg.arch} "
        f"{cfg.num_blocks}x{cfg.channels} at gen {gen:04d}): warm-starting on "
        f"{win_count} replay shard(s) ({epochs} epochs, lr={lr:g}, "
        f"samples/ep={spe}, include_prob={inc_prob})..."
    )
    prefix = cfg.tmp_ckpt_dir / f"upgrade_g{gen:04d}_e"
    best_pt, best_pth, best_metrics, elapsed = _run_train_net(
        cfg=cfg,
        prefix=prefix,
        prev_pth=None,
        epochs=epochs,
        lr=lr,
        samples_per_epoch=spe,
        include_prob=inc_prob,
        seed=5000 + gen,
        log_path=cfg.logs_dir / f"train_net_upgrade_gen{gen:04d}.log",
        legacy_before_gen=legacy_before,
    )
    tag = _arch_tag(cfg.arch, cfg.num_blocks, cfg.channels)
    out_pt = CKPT_DIR / f"{cfg.ckpt_prefix}_gen{gen:04d}_{tag}.pt"
    out_pth = CKPT_DIR / f"{cfg.ckpt_prefix}_gen{gen:04d}_{tag}.pth"
    _promote_checkpoint(cfg, best_pt, best_pth, out_pt, out_pth)
    for ep in range(epochs):
        pathlib.Path(f"{prefix}{ep}.pt").unlink(missing_ok=True)
        pathlib.Path(f"{prefix}{ep}.pth").unlink(missing_ok=True)

    _record_arch_upgrade(
        cfg,
        state,
        gen,
        out_pt,
        out_pth,
        method="shard_warm_start",
        old_spec=(old_arch_name, old_channels, old_blocks),
        extra={
            "shards": win_count,
            "epochs": epochs,
            "lr": lr,
            "train_sec": round(elapsed, 1),
            **best_metrics,
        },
    )
    log(
        f"Warm-start {cfg.arch} {cfg.num_blocks}x{cfg.channels} COMPLETE in "
        f"{elapsed:.1f}s -> {out_pt} | "
        f"val_total={best_metrics.get('val_total', -1):.4f} "
        f"(pol={best_metrics.get('val_policy', -1):.4f}, "
        f"win={best_metrics.get('val_win', -1):.4f}, "
        f"score={best_metrics.get('val_score', -1):.4f})"
    )
    return state


def _shard_generation_sgfs(
    cfg: RunConfig,
    gen: int,
    sgf_dir: pathlib.Path,
    sched: GenSchedule,
    n_games: int,
) -> tuple[pathlib.Path, dict[str, Any], float]:
    """Converts one gen's SGFs to audited shard and optional ownership."""
    shard_path = cfg.shards_dir / f"gen_{gen:04d}.npy"
    shard_tmp = cfg.shards_dir / f"gen_{gen:04d}.npy.tmp"
    own_path = _own_path_for(shard_path)
    own_tmp = _own_path_for(shard_tmp)
    cfg.shards_dir.mkdir(parents=True, exist_ok=True)
    shard_tmp.unlink(missing_ok=True)
    own_tmp.unlink(missing_ok=True)
    sh_t0 = time.monotonic()
    shard_cmd = [
        sys.executable,
        str(REPO_ROOT / "generate_data.py"),
        "read_from_sgf",
        str(sgf_dir),
        str(shard_tmp),
        "--min-playouts",
        str(sched.min_playouts),
        "--max-workers",
        str(cfg.cpu_workers),
        "--no-augment",
        "--skip-after-pass",
    ]
    if cfg.with_ownership:
        shard_cmd.append("--with-ownership")
    subprocess.run(shard_cmd, cwd=str(REPO_ROOT), check=True)
    if not shard_tmp.exists() or shard_tmp.stat().st_size == 0:
        shard_tmp.unlink(missing_ok=True)
        own_tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Gen {gen:04d} produced an empty shard from {n_games} games."
        )
    try:
        health = _audit_shard(shard_tmp)
    except ValueError:
        shard_tmp.unlink(missing_ok=True)
        own_tmp.unlink(missing_ok=True)
        raise
    # Remove stale ownership data before shard replace so an old .own.npy
    # cannot stay paired with the new shard.
    own_path.unlink(missing_ok=True)
    os.replace(shard_tmp, shard_path)
    if cfg.with_ownership and own_tmp.exists():
        os.replace(own_tmp, own_path)
    shutil.rmtree(sgf_dir, ignore_errors=True)
    return shard_path, health, time.monotonic() - sh_t0


def run_generation(cfg: RunConfig, state: dict[str, Any]) -> dict[str, Any]:
    """Runs one full self-play -> shard -> train generation."""
    gen = int(state["completed_gen"]) + 1
    arch_start = int(state.get("arch_start_gen", 0))
    sched = schedule_for_gen(gen, cfg.games_scale, arch_start_gen=arch_start)
    sgf_dir = cfg.sgf_root / f"gen_{gen:04d}"

    log(
        f"=== Gen {gen:04d} ({cfg.num_blocks}x{cfg.channels}): harvesting "
        f"{sched.target_games} PCR games (small={sched.pcr_small}, "
        f"big={sched.pcr_big}, min_p={sched.min_playouts}, "
        f"min_pass={sched.min_pass_stones}, lr={sched.lr:g}, "
        f"procs={cfg.selfplay_procs}x{cfg.threads}) ==="
    )
    n_games, sp_secs = harvest_selfplay(
        cfg, state["latest_pt"], sgf_dir, sched, gen=gen
    )
    sp_rate = n_games / max(sp_secs / 3600.0, 1e-6)
    log(
        f"Gen {gen:04d} self-play done: {n_games} games in {sp_secs:.1f}s "
        f"({sp_rate:.0f} games/hr)"
    )

    shard_path, health, sh_secs = _shard_generation_sgfs(
        cfg, gen, sgf_dir, sched, n_games
    )

    legacy_before = int(state.get("unaugmented_since_gen", 0))
    win_count, inc_prob = build_replay_window(
        cfg, sched.window_gens, unaugmented_since_gen=legacy_before
    )
    pos_s = (
        f"{health['b_win_pos_offb']:.0%}"
        if health["b_win_pos_offb"] is not None
        else "n/a"
    )
    neg_s = (
        f"{health['b_win_neg_offb']:.0%}"
        if health["b_win_neg_offb"] is not None
        else "n/a"
    )
    log(
        f"Gen {gen:04d} sharded in {sh_secs:.1f}s "
        f"({shard_path.stat().st_size / 1e6:.1f} MB | "
        f"B_win={health['b_win_rate']:.1%} "
        f"[offb>0:{pos_s}, offb<0:{neg_s}], "
        f"pass_p={health['mean_pass_p']:.3f}, "
        f"coupon_p={health['mean_coupon_p']:.3f}); "
        f"training on {win_count}-gen window (include_prob={inc_prob})"
    )

    out_pt, out_pth, metrics, tr_secs = train_generation(
        cfg,
        gen,
        state["latest_pth"],
        sched,
        inc_prob,
        legacy_before_gen=legacy_before,
    )

    state["completed_gen"] = gen
    state["total_games"] = int(state["total_games"]) + n_games
    state["latest_pt"] = str(out_pt)
    state["latest_pth"] = str(out_pth)
    state["arch"] = cfg.arch
    state["channels"] = cfg.channels
    state["num_blocks"] = cfg.num_blocks
    save_state(cfg, state)

    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gen": gen,
        "arch": cfg.arch,
        "channels": cfg.channels,
        "num_blocks": cfg.num_blocks,
        "games_added": n_games,
        "total_games": state["total_games"],
        "selfplay_sec": round(sp_secs, 1),
        "shard_sec": round(sh_secs, 1),
        "train_sec": round(tr_secs, 1),
        "games_per_hr": round(sp_rate, 1),
        "min_pass_stones": sched.min_pass_stones,
        "window_gens": win_count,
        "include_prob": inc_prob,
        "lr": sched.lr,
        **health,
        **metrics,
    }
    with cfg.metrics_path.open("a", encoding="utf-8") as fout:
        fout.write(json.dumps(record) + "\n")

    # Keep "Gen N COMPLETE |" in sync with _GEN_COMPLETE_RE in
    # tools/kaggle_session.py.
    log(
        f"Gen {gen:04d} COMPLETE | total_games={state['total_games']} | "
        f"val_total={metrics.get('val_total', -1):.4f} "
        f"(pol={metrics.get('val_policy', -1):.4f}, "
        f"win={metrics.get('val_win', -1):.4f}, "
        f"score={metrics.get('val_score', -1):.4f}) | "
        f"B_win={health['b_win_rate']:.1%}, "
        f"pass_p={health['mean_pass_p']:.3f} | train={tr_secs:.1f}s"
    )
    return state


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parses command-line flags."""
    parser = argparse.ArgumentParser(description="Roost indefinite trainer.")
    parser.add_argument("--run-dir", default="runs/gpu")
    parser.add_argument(
        "--ckpt-prefix",
        default="gpu",
        help="Checkpoint name prefix: checkpoints/<prefix>_genNNNN.pt.",
    )
    parser.add_argument(
        "--init-pth",
        default=None,
        help="Seed .pth state dict used only when run-dir has no state.json.",
    )
    parser.add_argument(
        "--init-gen",
        type=int,
        default=0,
        help="Generation number of the seed checkpoint.",
    )
    parser.add_argument(
        "--arch",
        choices=VALID_ARCHES,
        default=None,
        help="Model architecture (inherits on resume, else v1).",
    )
    parser.add_argument(
        "--channels",
        type=int,
        default=None,
        help="ResNet filter width (defaults to resumed arch, else 48).",
    )
    parser.add_argument(
        "--num-blocks",
        type=int,
        default=None,
        help="Residual block count (defaults to resumed arch, else 4).",
    )
    parser.add_argument(
        "--allow-arch-downgrade",
        action="store_true",
        help="Allow shrinking channels or blocks when resuming a run.",
    )
    parser.add_argument(
        "--warm-start-epochs",
        type=int,
        default=6,
        help="Supervised epochs on kept shards when scaling architecture.",
    )
    parser.add_argument(
        "--warm-start-lr",
        type=float,
        default=1e-3,
        help="Learning rate for architecture-upgrade warm-start.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=104,
        help="Self-play threads per process (must exceed NN batch of 96).",
    )
    parser.add_argument(
        "--selfplay-procs",
        type=int,
        default=1,
        help="Parallel generate_data_pcr processes (more = busier GPU).",
    )
    parser.add_argument(
        "--games-scale",
        type=float,
        default=1.0,
        help="Multiplier on games/generation and samples/epoch.",
    )
    parser.add_argument(
        "--cpu-workers",
        type=int,
        default=os.cpu_count() or 2,
        help="Workers for SGF sharding and CPU training threads.",
    )
    parser.add_argument(
        "--max-window-gb",
        type=float,
        default=1.1,
        help="On-disk replay window budget before subsampling (GB).",
    )
    parser.add_argument(
        "--max-gens",
        type=int,
        default=0,
        help="Stop after this many additional generations (0=infinite).",
    )
    parser.add_argument(
        "--max-hours",
        type=float,
        default=0.0,
        help="Wall-clock budget in hours (0=unlimited).",
    )
    parser.add_argument(
        "--no-promote-envgo",
        action="store_true",
        help="Do not overwrite checkpoints/envgo_0.* (side/smoke runs).",
    )
    parser.add_argument(
        "--gpus",
        type=int,
        default=0,
        help="Pin self-play process k to GPU k %% N (0 = leave CUDA default).",
    )
    parser.add_argument(
        "--collapse-patience",
        type=int,
        default=6,
        help="Stop + roll back after this many consecutive one-sided gens "
        "(0 disables the collapse guard).",
    )
    parser.add_argument(
        "--collapse-min-bwin",
        type=float,
        default=0.08,
        help="Healthy B_win band is [x, 1-x]; outside it a gen is one-sided.",
    )
    parser.add_argument(
        "--clear-collapse",
        action="store_true",
        help="Resume a run the collapse guard stopped (from its rollback "
        "checkpoint), after the underlying cause has been fixed.",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Enable CUDA mixed precision in train_net.py.",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Enable FP16 self-play inference in generate_data_pcr.",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=None,
        help="Optional weight decay for train_net.py (must be >= 0).",
    )
    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=None,
        help="Optional gradient L2 norm cap for train_net.py (0 disables).",
    )
    parser.add_argument(
        "--with-ownership",
        action="store_true",
        help="Generate companion .own.npy ownership maps from SGFs.",
    )
    return parser.parse_args(argv)


def _handle_collapse(
    cfg: RunConfig,
    state: dict[str, Any],
    collapse: dict[str, Any],
    patience: int,
    min_bwin: float,
) -> None:
    """Rolls back weights, quarantines bad shards/ckpts, and exits with 3."""
    rollback = collapse["rollback"]
    if rollback is not None:
        state["latest_pt"] = rollback["pt"]
        state["latest_pth"] = rollback["pth"]
        rb_pt = pathlib.Path(rollback["pt"])
        rb_pth = pathlib.Path(rollback["pth"])
        _publish_latest_checkpoint(cfg, rb_pt, rb_pth)
    moved_shards = quarantine_collapsed_shards(cfg, collapse["first_bad_gen"])
    moved_ckpts = quarantine_collapsed_checkpoints(
        cfg, collapse["first_bad_gen"]
    )
    collapse["quarantined_shards"] = moved_shards
    collapse["quarantined_checkpoints"] = moved_ckpts
    state["collapse"] = collapse
    save_state(cfg, state)
    log("!" * 72)
    log(
        f"COLLAPSE GUARD: B_win outside "
        f"[{min_bwin:.0%}, {1 - min_bwin:.0%}] for {patience} gens "
        f"(gens {collapse['first_bad_gen']}-{collapse['detected_at_gen']}: "
        f"{collapse['b_win_rates']})."
    )
    log(
        "Rolled state back to "
        + (rollback["pt"] if rollback else "<no milestone found>")
        + f" (quarantined {moved_shards} shard(s), "
        + f"{moved_ckpts} checkpoint file(s)). "
        + "Training stopped; inspect, fix, then --clear-collapse."
    )
    log("!" * 72)
    sys.exit(3)


def _resolve_target_arch_spec(
    run_dir: pathlib.Path,
    ckpt_prefix: str,
    init_pth: pathlib.Path | None,
    init_gen: int,
    req_arch: str | None,
    req_channels: int | None,
    req_num_blocks: int | None,
) -> tuple[str, int, int]:
    """Resolves target arch spec, inheriting prior state on resume."""
    inherited: tuple[str, int, int] | None = None
    state_path = run_dir / "state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        latest_pth = pathlib.Path(state["latest_pth"])
        if not latest_pth.exists() and (CKPT_DIR / latest_pth.name).exists():
            latest_pth = CKPT_DIR / latest_pth.name
        inherited = _resolve_old_arch_spec(state, latest_pth)
    else:
        seed = init_pth or (CKPT_DIR / f"{ckpt_prefix}_gen{init_gen:04d}.pth")
        if seed.exists():
            inherited = checkpoint_arch_spec(seed)
    base_a, base_c, base_b = (
        inherited if inherited is not None else (ARCH, CHANNELS, NUM_BLOCKS)
    )
    arch = req_arch if req_arch is not None else base_a
    channels = req_channels if req_channels is not None else base_c
    num_blocks = req_num_blocks if req_num_blocks is not None else base_b
    return arch, channels, num_blocks


def _handle_sigterm(signum: int, _frame: types.FrameType | None) -> None:
    """Raises SystemExit on SIGTERM so finally blocks stop child processes."""
    raise SystemExit(128 + signum)


def _build_run_config(
    args: argparse.Namespace,
) -> tuple[RunConfig, pathlib.Path | None]:
    """Validates CLI args, resolves target arch, and builds ``RunConfig``."""
    if args.threads <= 96:
        raise SystemExit("--threads must exceed the NN batch size of 96.")
    if args.channels is not None and args.channels < 1:
        raise SystemExit("--channels must be >= 1.")
    if args.num_blocks is not None and args.num_blocks < 1:
        raise SystemExit("--num-blocks must be >= 1.")
    if args.warm_start_epochs < 1 or args.warm_start_lr <= 0.0:
        raise SystemExit(
            "--warm-start-epochs must be >= 1 and --warm-start-lr > 0."
        )
    if args.weight_decay is not None and (
        not math.isfinite(args.weight_decay) or args.weight_decay < 0.0
    ):
        raise SystemExit("--weight-decay must be finite and >= 0.")
    if args.max_grad_norm is not None and (
        not math.isfinite(args.max_grad_norm) or args.max_grad_norm < 0.0
    ):
        raise SystemExit("--max-grad-norm must be finite and >= 0.")
    run_dir = pathlib.Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = REPO_ROOT / run_dir
    init_pth = pathlib.Path(args.init_pth) if args.init_pth else None
    arch, channels, num_blocks = _resolve_target_arch_spec(
        run_dir=run_dir,
        ckpt_prefix=args.ckpt_prefix,
        init_pth=init_pth,
        init_gen=args.init_gen,
        req_arch=args.arch,
        req_channels=args.channels,
        req_num_blocks=args.num_blocks,
    )
    cfg = RunConfig(
        run_dir=run_dir,
        ckpt_prefix=args.ckpt_prefix,
        threads=args.threads,
        selfplay_procs=max(1, args.selfplay_procs),
        games_scale=args.games_scale,
        cpu_workers=max(1, args.cpu_workers),
        max_window_bytes=int(args.max_window_gb * 1e9),
        promote_envgo=not args.no_promote_envgo,
        gpus=max(0, args.gpus),
        arch=arch,
        channels=channels,
        num_blocks=num_blocks,
        amp=args.amp,
        fp16_selfplay=args.fp16,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        with_ownership=args.with_ownership,
    )
    if cfg.with_ownership and cfg.arch == ARCH:
        log(
            "Warning: --with-ownership writes .own.npy files, but "
            "architecture v1 ignores ownership targets; pass --arch v2 to "
            "train the ownership head."
        )
    return cfg, init_pth


def main() -> None:
    """Runs the continuous resumable PCR self-play + training loop."""
    run_start = time.monotonic()
    signal.signal(signal.SIGTERM, _handle_sigterm)
    args = _parse_args()
    cfg, init_pth = _build_run_config(args)
    if not ROOST_BIN.exists():
        raise SystemExit(f"Missing engine binary {ROOST_BIN}; build it first.")
    # checkpoints/ is gitignored, so fresh clones (e.g. Kaggle) lack it.
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    state = load_state(cfg, init_pth, args.init_gen)
    if state.get("collapse"):
        if not args.clear_collapse:
            raise SystemExit(
                f"Run {cfg.run_dir} was stopped by the collapse guard: "
                f"{json.dumps(state['collapse'])}. Fix the cause, then resume "
                "with --clear-collapse (continues from the rollback "
                "checkpoint) or start a fresh --run-dir."
            )
        log(f"Clearing collapse flag; resuming from {state['latest_pt']}.")
        state["collapse_cleared_at_gen"] = int(state["completed_gen"])
        state.pop("collapse")
    state = warm_start_architecture(
        cfg,
        state,
        epochs=args.warm_start_epochs,
        lr=args.warm_start_lr,
        allow_arch_downgrade=args.allow_arch_downgrade,
    )
    save_state(cfg, state)

    # Keep "Starting trainer at gen N" in sync with _TRAINER_START_RE in
    # tools/kaggle_session.py.
    log(
        f"Starting trainer at gen {state['completed_gen']} "
        f"({cfg.num_blocks}x{cfg.channels}, "
        f"total_games={state['total_games']}, model={state['latest_pt']}, "
        f"run_dir={cfg.run_dir})"
    )
    gens_this_run = 0
    while True:
        if args.max_gens > 0 and gens_this_run >= args.max_gens:
            log(f"Reached --max-gens={args.max_gens}. Stopping cleanly.")
            break
        hours = (time.monotonic() - run_start) / 3600.0
        if args.max_hours > 0 and hours >= args.max_hours:
            log(
                f"Reached --max-hours={args.max_hours:.3f} "
                f"(elapsed={hours:.3f}h). Stopping cleanly."
            )
            break
        state = run_generation(cfg, state)
        gens_this_run += 1
        collapse = detect_collapse(
            cfg, state, args.collapse_patience, args.collapse_min_bwin
        )
        if collapse is not None:
            _handle_collapse(
                cfg,
                state,
                collapse,
                args.collapse_patience,
                args.collapse_min_bwin,
            )


if __name__ == "__main__":
    main()
