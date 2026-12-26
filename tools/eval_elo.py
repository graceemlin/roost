"""Head-to-head checkpoint Elo evaluator wrapping ``roost test_strength``.

Runs color-balanced matches between a baseline TorchScript checkpoint (anchored
at 0 Elo) and one or more trained checkpoints via the compiled C++ engine,
computes exact win/draw/loss scores, logistic Elo deltas with 95% Wilson
confidence intervals, and optionally joins validation losses from
``metrics.jsonl``.

Example:
    python3 tools/eval_elo.py \
        --baseline checkpoints/gpu_gen0000.pt \
        --checkpoints checkpoints/gpu_gen0010.pt checkpoints/gpu_latest.pt \
        --metrics runs/gpu/metrics.jsonl \
        --games 100 --playouts 100 --markdown
"""

import argparse
import dataclasses
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import tempfile

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import generate_data  # noqa: E402

ROOST_BIN = REPO_ROOT / "cpp" / "build-release" / "roost"
_GEN_RE = re.compile(r"gen(\d+)(?:_(?:v\d+_)?b\d+c\d+)?\.pt$")
_WILSON_Z = 1.959963984540054
_MAX_OPENING_SEED = (1 << 32) - 1


@dataclasses.dataclass(frozen=True)
class EloRow:
    """Head-to-head match statistics and Elo estimate against the baseline."""

    label: str
    gen: int | None
    total_games: int | None
    val_total: float | None
    wins: int
    draws: int
    losses: int
    score_rate: float
    elo: float | None
    elo_lo: float | None
    elo_hi: float | None
    opponent_label: str = "Gen 0"
    cumulative_elo: float | None = None


def wilson_interval(
    score: float, total: int, z: float = _WILSON_Z
) -> tuple[float, float]:
    """Computes the Wilson score confidence interval for ``score / total``."""
    if total <= 0:
        raise ValueError("total must be positive.")
    p = max(0.0, min(1.0, score / total))
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total) / denom
    return max(0.0, center - half), min(1.0, center + half)


def score_to_elo(p: float) -> float | None:
    """Converts win-score rate ``p`` in ``(0, 1)`` to logistic Elo delta."""
    if p <= 0.0 or p >= 1.0:
        return None
    return -400.0 * math.log10((1.0 / p) - 1.0)


def parse_match_sgfs(sgf_dir: pathlib.Path) -> tuple[int, int, int]:
    """Parses ``test_strength`` SGFs into ``(wins, draws, losses)`` for model 1.

    In ``TestStrength``, even game IDs seat model 1 as Black and odd game IDs
    seat model 1 as White.
    """
    wins = 0
    draws = 0
    losses = 0
    for path in sorted(sgf_dir.glob("*.sgf")):
        if not path.stem.isdigit():
            continue
        game_id = int(path.stem)
        win_black, _ = generate_data.parse_sgf_result(
            path.read_text(encoding="utf-8")
        )
        m1_result = win_black if (game_id % 2 == 0) else -win_black
        if m1_result > 0.0:
            wins += 1
        elif m1_result < 0.0:
            losses += 1
        else:
            draws += 1
    return wins, draws, losses


def infer_gen(path: pathlib.Path) -> int | None:
    """Extracts integer generation from ``*_genNNNN[_bBcC].pt`` names."""
    match = _GEN_RE.search(path.name)
    return int(match.group(1)) if match else None


def load_metrics_by_gen(
    metrics_path: pathlib.Path,
) -> dict[int, dict[str, int | float]]:
    """Loads per-generation ``total_games`` and ``val_total`` from JSONL."""
    out: dict[int, dict[str, int | float]] = {}
    if not metrics_path.exists():
        return out
    for line in metrics_path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "gen" in rec:
            out[int(rec["gen"])] = rec
    return out


def _validate_opening_seed(opening_seed: int | None) -> None:
    """Checks that an optional opening seed fits in uint32."""
    if opening_seed is not None and (
        isinstance(opening_seed, bool)
        or not 0 <= opening_seed <= _MAX_OPENING_SEED
    ):
        raise ValueError(f"--opening-seed must be in [0, {_MAX_OPENING_SEED}].")


def run_match(
    candidate: pathlib.Path,
    baseline: pathlib.Path,
    games: int,
    threads: int,
    playouts: int,
    roost_bin: pathlib.Path = ROOST_BIN,
    opening_seed: int | None = None,
) -> tuple[int, int, int]:
    """Runs ``roost test_strength`` in a temp directory and parses results."""
    if games < 2 or games % 2 != 0:
        raise ValueError(
            "--games must be a positive even integer for paired openings."
        )
    if threads < 1:
        raise ValueError("--threads must be >= 1.")
    _validate_opening_seed(opening_seed)
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    with tempfile.TemporaryDirectory(prefix="roost_elo_") as tmp:
        tmp_path = pathlib.Path(tmp)
        cmd = [
            str(roost_bin.resolve()),
            "test_strength",
            str(candidate.resolve()),
            str(baseline.resolve()),
            str(games),
            str(threads),
            str(playouts),
            "--output-dir",
            str(tmp_path),
        ]
        if opening_seed is not None:
            cmd.extend(["--opening-seed", str(opening_seed)])
        res = subprocess.run(
            cmd,
            cwd=str(tmp_path),
            env=env,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        if res.returncode != 0:
            if res.stderr:
                print(res.stderr, file=sys.stderr, end="", flush=True)
            raise subprocess.CalledProcessError(
                res.returncode, cmd, stderr=res.stderr
            )
        return parse_match_sgfs(tmp_path)


def build_row(
    label: str,
    gen: int | None,
    wins: int,
    draws: int,
    losses: int,
    metrics: dict[int, dict[str, int | float]],
    opponent_label: str = "Gen 0",
    cumulative_elo: float | None = None,
) -> EloRow:
    """Constructs an ``EloRow`` with Wilson CI and optional training metrics."""
    total = wins + draws + losses
    score = wins + 0.5 * draws
    rate = score / total if total > 0 else 0.5
    elo = score_to_elo(rate) if total > 0 else 0.0
    elo_lo: float | None = None
    elo_hi: float | None = None
    if total > 0:
        lo_p, hi_p = wilson_interval(score, total)
        elo_lo = score_to_elo(lo_p)
        elo_hi = score_to_elo(hi_p)
    rec = metrics.get(gen) if gen is not None else None
    total_games = (
        int(rec["total_games"]) if rec and "total_games" in rec else None
    )
    val_total = float(rec["val_total"]) if rec and "val_total" in rec else None
    return EloRow(
        label=label,
        gen=gen,
        total_games=total_games,
        val_total=val_total,
        wins=wins,
        draws=draws,
        losses=losses,
        score_rate=rate,
        elo=elo,
        elo_lo=elo_lo,
        elo_hi=elo_hi,
        opponent_label=opponent_label,
        cumulative_elo=cumulative_elo,
    )


def format_elo(row: EloRow) -> str:
    """Formats an Elo estimate and 95% Wilson CI cleanly for Markdown."""
    if row.wins + row.draws + row.losses == 0:
        return "`0` (anchor)"
    if row.elo is None:
        bound = row.elo_lo if row.score_rate >= 1.0 else row.elo_hi
        if bound is None:
            return "`+inf`" if row.score_rate >= 1.0 else "`-inf`"
        sign = ">" if row.score_rate >= 1.0 else "<"
        return f"`{sign}{bound:+.0f}`"
    lo_s = f"{row.elo_lo:+.0f}" if row.elo_lo is not None else "-inf"
    hi_s = f"{row.elo_hi:+.0f}" if row.elo_hi is not None else "+inf"
    return f"`{row.elo:+.0f}` (`[{lo_s}, {hi_s}]`)"


def format_markdown(
    rows: list[EloRow], playouts: int, ladder: bool = False
) -> str:
    """Formats Elo evaluation rows as a GitHub-flavored Markdown table."""
    if ladder:
        lines = [
            "| Checkpoint | Self-Play Games | Val Loss | "
            f"W-D-L vs Prev ({playouts}p) | Score | Step Elo (95% CI) | "
            "Cumulative Elo |",
            "|---|---:|---:|:---:|---:|---:|---:|",
        ]
    else:
        base_label = rows[0].label if rows else "Gen 0"
        lines = [
            "| Checkpoint | Self-Play Games | Val Loss | "
            f"W-D-L vs {base_label} ({playouts}p) | Score | Elo (95% CI) |",
            "|---|---:|---:|:---:|---:|---:|",
        ]
    for row in rows:
        games_s = f"`{row.total_games}`" if row.total_games is not None else "—"
        val_s = f"`{row.val_total:.3f}`" if row.val_total is not None else "—"
        if row.wins + row.draws + row.losses == 0:
            wdl_s = "—"
            score_s = "—"
        else:
            wdl_s = f"`{row.wins}-{row.draws}-{row.losses}`"
            score_s = f"`{row.score_rate:.1%}`"
        if ladder:
            cum_s = (
                "`0` (anchor)"
                if row.wins + row.draws + row.losses == 0
                else (
                    f"`{row.cumulative_elo:+.0f}`"
                    if row.cumulative_elo is not None
                    else "—"
                )
            )
            lines.append(
                f"| {row.label} | {games_s} | {val_s} | {wdl_s} | "
                f"{score_s} | {format_elo(row)} | {cum_s} |"
            )
        else:
            lines.append(
                f"| {row.label} | {games_s} | {val_s} | {wdl_s} | "
                f"{score_s} | {format_elo(row)} |"
            )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Builds the CLI argument parser for ``tools/eval_elo.py``."""
    parser = argparse.ArgumentParser(
        description="Evaluate Roost TorchScript checkpoints vs a baseline."
    )
    parser.add_argument(
        "--baseline",
        required=True,
        help="Baseline .pt checkpoint anchored at 0 Elo (e.g. gen0000.pt).",
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help="One or more candidate .pt checkpoints to evaluate.",
    )
    parser.add_argument(
        "--metrics",
        default=None,
        help="Optional metrics.jsonl path for self-play games and val_total.",
    )
    parser.add_argument("--games", type=int, default=64)
    parser.add_argument("--threads", type=int, default=48)
    parser.add_argument("--playouts", type=int, default=100)
    parser.add_argument(
        "--opening-seed",
        type=int,
        default=None,
        help="Optional uint32 seed for test_strength paired openings.",
    )
    parser.add_argument(
        "--ladder",
        action="store_true",
        help="Evaluate each checkpoint against the previous milestone.",
    )
    parser.add_argument("--markdown", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for head-to-head checkpoint Elo evaluation."""
    args = build_arg_parser().parse_args(argv)
    if args.games < 2 or args.games % 2 != 0:
        raise SystemExit(
            "--games must be a positive even integer for paired openings."
        )
    if args.threads < 1:
        raise SystemExit("--threads must be >= 1.")
    try:
        _validate_opening_seed(args.opening_seed)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    baseline = pathlib.Path(args.baseline)
    metrics = (
        load_metrics_by_gen(pathlib.Path(args.metrics)) if args.metrics else {}
    )
    base_gen = infer_gen(baseline)
    base_label = f"Gen {base_gen}" if base_gen is not None else baseline.stem
    rows = [
        build_row(
            base_label,
            base_gen,
            0,
            0,
            0,
            metrics,
            opponent_label=base_label,
            cumulative_elo=0.0,
        )
    ]
    prev_ckpt = baseline
    prev_label = base_label
    cum_elo: float | None = 0.0
    for raw_ckpt in args.checkpoints:
        ckpt = pathlib.Path(raw_ckpt)
        gen = infer_gen(ckpt)
        opponent = prev_ckpt if args.ladder else baseline
        opp_label = prev_label if args.ladder else base_label
        wins, draws, losses = run_match(
            ckpt,
            opponent,
            args.games,
            args.threads,
            args.playouts,
            opening_seed=args.opening_seed,
        )
        label = f"Gen {gen}" if gen is not None else ckpt.stem
        step_row = build_row(
            label,
            gen,
            wins,
            draws,
            losses,
            metrics,
            opponent_label=opp_label,
        )
        if args.ladder:
            if cum_elo is not None and step_row.elo is not None:
                cum_elo += step_row.elo
            else:
                cum_elo = None
            step_row = dataclasses.replace(step_row, cumulative_elo=cum_elo)
            prev_ckpt = ckpt
            prev_label = label
        print(
            f"[eval_elo] {label} vs {opp_label}: "
            f"{wins}-{draws}-{losses} ({step_row.score_rate:.1%}, "
            f"{format_elo(step_row)})",
            file=sys.stderr,
            flush=True,
        )
        rows.append(step_row)

    if args.as_json:
        print(json.dumps([dataclasses.asdict(r) for r in rows], indent=2))
    elif args.markdown:
        print(format_markdown(rows, playouts=args.playouts, ladder=args.ladder))
    else:
        for row in rows:
            wdl = f"{row.wins:3d}-{row.draws:2d}-{row.losses:3d}"
            print(
                f"{row.label:12s} | {wdl} | {row.score_rate:5.1%} | "
                f"{format_elo(row)}"
            )


if __name__ == "__main__":
    main()
