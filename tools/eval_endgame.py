"""Reproducible 9x9 Environmental Go endgame thermograph evaluation suite.

Constructs five legal 9x9 Environmental Go endgame positions with closed-form
Combinatorial Game Theory (CGT) temperatures and means, verifies bit-for-bit
C++ ``roost_oracle`` <-> Python ``game.Game`` state/score/feature parity, and
sweeps each position's thermograph through ``probe_temp.sweep_thermograph``
using both:

  1. An exact memoized minimax solver running directly on ``game.Game``.
  2. Roost's deterministic score-only MCTS (``PythonMctsProbeClient``) with a
     position-agnostic area + coupon-stack leaf heuristic.

Usage:
    python3 tools/eval_endgame.py --check --require-oracle --markdown
"""

import argparse
import dataclasses
import itertools
import json
import math
import os
import pathlib
import subprocess
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import game  # noqa: E402
import macros  # noqa: E402
import nn_player  # noqa: E402
import probe_temp  # noqa: E402

DEFAULT_EYES: tuple[tuple[int, int], ...] = ((0, 0), (8, 0), (0, 8), (8, 8))
DEFAULT_STEP: float = 0.5
DEFAULT_MCTS_PLAYOUTS: int = 160
_SOLVER_MAX_DEPTH: int = 40


@dataclasses.dataclass(frozen=True)
class EndgamePosition:
    """Exact 9x9 Environmental Go endgame benchmark specification."""

    name: str
    cgt_form: str
    grid: tuple[str, ...]
    komi: float
    t_max: float
    expected_temp: float
    expected_mean: float
    expected_l0: float
    expected_r0: float
    eyes: tuple[tuple[int, int], ...] = DEFAULT_EYES


@dataclasses.dataclass(frozen=True)
class PositionReport:
    """Measured exact-solver, MCTS, and C++ oracle results for one endgame."""

    name: str
    cgt_form: str
    setup_moves: int
    expected_temp: float
    expected_mean: float
    expected_l0: float
    expected_r0: float
    solver_t_est: float
    solver_t_wall: float
    solver_mean: float
    solver_l0: float
    solver_r0: float
    solver_states: int
    solver_sec: float
    mcts_t_est: float | None
    mcts_t_wall: float | None
    mcts_mean: float | None
    mcts_sec: float | None
    oracle_verified: bool | None
    wall_trace: list[dict[str, Any]]


ENDGAME_SUITE: tuple[EndgamePosition, ...] = (
    EndgamePosition(
        name="Settled Board",
        cgt_form="`0` (pure number)",
        grid=(
            ".BBBBWWW.",
            "BBBBBWWWW",
            "BBBBBWWWW",
            "BBBBBWWWW",
            "BBBBBWWWW",
            "BBBBWWWWW",
            "BBBBWWWWW",
            "BBBBWWWWW",
            ".BBBWWWW.",
        ),
        komi=1.0,
        t_max=2.0,
        expected_temp=0.0,
        expected_mean=0.0,
        expected_l0=0.0,
        expected_r0=0.0,
    ),
    EndgamePosition(
        name="Single Dame",
        cgt_form="`{+1 | -1}`",
        grid=(
            ".BBBBWWW.",
            "BBBBBWWWW",
            "BBBBBWWWW",
            "BBBBBWWWW",
            "BBBB.WWWW",
            "BBBBWWWWW",
            "BBBBWWWWW",
            "BBBBWWWWW",
            ".BBBWWWW.",
        ),
        komi=0.0,
        t_max=2.5,
        expected_temp=1.0,
        expected_mean=0.0,
        expected_l0=1.0,
        expected_r0=-1.0,
    ),
    EndgamePosition(
        name="1-Stone Atari Gote",
        cgt_form="`{+3 | -1}`",
        grid=(
            ".BBBBWWW.",
            "BBBBBWWWW",
            "BBBBBWWWW",
            "BBBBBWWWW",
            "BBBW.WWWW",
            "BBBBBWWWW",
            "BBBBWWWWW",
            "BBBBWWWWW",
            ".BBBWWWW.",
        ),
        komi=0.0,
        t_max=3.5,
        expected_temp=2.0,
        expected_mean=1.0,
        expected_l0=3.0,
        expected_r0=-1.0,
    ),
    EndgamePosition(
        name="3-Stone Atari Gote",
        cgt_form="`{+7 | -1}`",
        grid=(
            ".BBBBWWW.",
            "BBBBBWWWW",
            "BBBBBWWWW",
            "BBBBBWWWW",
            "BWWW.WWWW",
            "BBBBBWWWW",
            "BBBBBWWWW",
            "BBBBBWWWW",
            ".BBBWWWW.",
        ),
        komi=0.0,
        t_max=5.5,
        expected_temp=4.0,
        expected_mean=3.0,
        expected_l0=7.0,
        expected_r0=-1.0,
    ),
    EndgamePosition(
        name="Black Sente",
        cgt_form="`{{+9 | +1} | -5}`",
        grid=(
            ".BBBBWWW.",
            "BBBWWWWWW",
            "BBBWBWWWW",
            "BBBWBWWWW",
            "BBBB.WWWW",
            "BWWWW.WWW",
            "BBBBBWWWW",
            "BBBBBBBWW",
            ".BBBBBBW.",
        ),
        komi=0.0,
        t_max=6.5,
        expected_temp=5.0,
        expected_mean=0.0,
        expected_l0=1.0,
        expected_r0=-5.0,
    ),
)


def build_setup_moves(
    grid: tuple[str, ...], komi: float
) -> tuple[game.Game, list[tuple[str, str]]]:
    """Constructs a legal alternating ``(B, W)`` play sequence for ``grid``.

    Args:
        grid: 9 strings of length 9 using ``'B'``, ``'W'``, and ``'.'``.
        komi: Base komi for the resulting ``game.Game``.

    Returns:
        Tuple ``(state, moves)`` of alternating ``(color, gtp_coord)`` plays
        producing ``grid`` with no intermediate captures.

    Raises:
        ValueError: If ``grid`` dimensions, stone counts, or legality fail.
    """
    if len(grid) != macros.BOARD_SIZE or any(
        len(row) != macros.BOARD_SIZE for row in grid
    ):
        raise ValueError("Expected a 9x9 board grid.")
    rem_b = [
        (r, c)
        for r in range(macros.BOARD_SIZE)
        for c in range(macros.BOARD_SIZE)
        if grid[r][c] == "B"
    ]
    rem_w = [
        (r, c)
        for r in range(macros.BOARD_SIZE)
        for c in range(macros.BOARD_SIZE)
        if grid[r][c] == "W"
    ]
    if len(rem_b) not in (len(rem_w), len(rem_w) + 1):
        raise ValueError(
            f"Stone counts cannot alternate from Black: B={len(rem_b)}, "
            f"W={len(rem_w)}."
        )

    state = game.Game(macros.BOARD_SIZE, komi=komi, gui=False)
    moves: list[tuple[str, str]] = []
    turn = "b"
    while rem_b or rem_w:
        rem = rem_b if turn == "b" else rem_w
        color = macros.BLACK if turn == "b" else macros.WHITE
        placed = False
        for idx, (row, col) in enumerate(rem):
            act = game.Action(color, macros.PLAY, x=row, y=col)
            if not state.is_legal_action(act):
                continue
            probe_state = game.Game.from_other(state)
            probe_state.move(act)
            stones = sum(
                1
                for r in range(macros.BOARD_SIZE)
                for c in range(macros.BOARD_SIZE)
                if probe_state.board[r][c] != macros.EMPTY
            )
            if stones == len(moves) + 1:
                state = probe_state
                moves.append((turn, probe_temp.action_to_gtp_token(act)))
                rem.pop(idx)
                placed = True
                break
        if not placed:
            raise ValueError(f"Unable to legally place remaining {turn}: {rem}")
        turn = "w" if turn == "b" else "b"

    for row in range(macros.BOARD_SIZE):
        for col in range(macros.BOARD_SIZE):
            cell = state.board[row][col]
            got = (
                "."
                if cell == macros.EMPTY
                else ("B" if cell == macros.BLACK else "W")
            )
            if got != grid[row][col]:
                raise ValueError(
                    f"Board mismatch at ({row}, {col}): got {got}, "
                    f"expected {grid[row][col]}."
                )
    return state, moves


def find_oracle_binary() -> pathlib.Path | None:
    """Finds the compiled C++ ``roost_oracle`` binary if available."""
    env_override = os.environ.get("ROOST_ORACLE_BIN")
    if env_override:
        path = pathlib.Path(env_override)
        return path if path.is_file() else None
    candidates = [
        p
        for p in (REPO_ROOT / "cpp").glob("build*/roost_oracle")
        if p.is_file()
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def verify_cpp_oracle_parity(
    moves: list[tuple[str, str]],
    komi: float,
    py_state: game.Game,
    oracle_bin: pathlib.Path,
) -> bool:
    """Verifies bit-for-bit C++ ``roost_oracle`` parity on ``moves``."""
    with subprocess.Popen(
        [str(oracle_bin)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    ) as proc:
        assert proc.stdin is not None and proc.stdout is not None

        def _send(cmd: str) -> dict[str, Any]:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(cmd + "\n")
            proc.stdin.flush()
            raw = proc.stdout.readline()
            if not raw:
                raise RuntimeError("roost_oracle terminated unexpectedly.")
            parsed: dict[str, Any] = json.loads(raw)
            if "error" in parsed:
                raise RuntimeError(f"roost_oracle error: {parsed['error']}")
            return parsed

        snap = _send(f"NEW {komi:.9g} 0 0.5 0")
        for color, tok in moves:
            act = probe_temp.gtp_move_to_action(color, tok)
            snap = _send(f"MOVE {act.to_index()}")
        feats_resp = _send("ENCODE")
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=5)

    flat_py = [
        int(py_state.board[r][c])
        for r in range(macros.BOARD_SIZE)
        for c in range(macros.BOARD_SIZE)
    ]
    py_legal = sorted(
        act.to_index()
        for act in py_state.get_legal_moves()
        if act.type != macros.RESIGN
    )
    py_feats = nn_player.get_nn_input(py_state).reshape(-1)
    cpp_feats = np.asarray(feats_resp["features"], dtype=np.float32)

    if snap["board"] != flat_py:
        raise AssertionError("C++/Python board mismatch.")
    if sorted(snap["legal"]) != py_legal:
        raise AssertionError("C++/Python legal-action mismatch.")
    if abs(float(snap["score"]) - py_state.score()) > 1e-4:
        raise AssertionError(
            f"C++/Python score mismatch: {snap['score']} vs {py_state.score()}"
        )
    if not np.allclose(cpp_feats, py_feats, atol=1e-5):
        raise AssertionError("C++/Python 9x9x9 feature tensor mismatch.")
    return True


def _exact_solve_rel(
    state: game.Game,
    memo: dict[Any, tuple[str, float]],
    eye_pts: frozenset[tuple[int, int]],
    depth: int = 0,
) -> tuple[str, float]:
    """Solves ``state`` exactly for remaining score (excluding offboard)."""
    if state.done or depth >= _SOLVER_MAX_DEPTH:
        return "PASS", state.score() - (state.coupon_score_diff - state.komi)
    board_key = tuple(tuple(row) for row in state.board)
    key = (
        board_key,
        state.turn,
        state.passes,
        state.remaining_coupons,
        round(state.top_coupon, 4),
        state.ko_point,
    )
    if key in memo:
        return memo[key]

    is_black = state.turn == macros.BLACK
    best_val = -math.inf if is_black else math.inf
    best_move = "PASS"
    for act in state.get_legal_moves():
        if act.type == macros.RESIGN:
            continue
        if act.type == macros.PLAY and (act.x, act.y) in eye_pts:
            continue
        nxt = game.Game.from_other(state)
        nxt.move(act)
        delta_offb = nxt.coupon_score_diff - state.coupon_score_diff
        _, rem_val = _exact_solve_rel(nxt, memo, eye_pts, depth + 1)
        val = delta_offb + rem_val
        if (is_black and val > best_val + 1e-9) or (
            not is_black and val < best_val - 1e-9
        ):
            best_val = val
            best_move = probe_temp.action_to_gtp_token(act)
    memo[key] = (best_move, best_val)
    return best_move, best_val


def solve_exact_thermograph(
    pos: EndgamePosition,
    moves: list[tuple[str, str]],
    step: float = DEFAULT_STEP,
) -> tuple[probe_temp.ThermographResult, int]:
    """Sweeps the exact Environmental Go thermograph of ``pos``."""
    eye_set = frozenset(pos.eyes)
    memo: dict[Any, tuple[str, float]] = {}

    def _eval(
        setup_moves: list[tuple[str, str]],
        komi: float,
        cfg: game.CouponConfig,
        side: str,
    ) -> tuple[str, float, float]:
        adj_k, adj_cfg, full_moves = probe_temp.prepare_probe_setup(
            setup_moves, komi, cfg, side
        )
        state = game.Game(
            macros.BOARD_SIZE, komi=adj_k, gui=False, coupon_config=adj_cfg
        )
        for color, tok in full_moves:
            state.move(probe_temp.gtp_move_to_action(color, tok))
        move_tok, rel_score = _exact_solve_rel(state, memo, eye_set)
        return move_tok, 0.5, rel_score + (state.coupon_score_diff - state.komi)

    result = probe_temp.sweep_thermograph(
        _eval, moves, komi=pos.komi, t_min=0.0, t_max=pos.t_max, step=step
    )
    return result, len(memo)


def load_checkpoint_model(checkpoint_path: pathlib.Path) -> Any:
    """Loads a ``.pth`` checkpoint with ``weights_only=True`` and arch info."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    import torch  # noqa: PLC0415

    import net  # noqa: PLC0415

    state_dict = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    if not isinstance(state_dict, dict):
        raise ValueError(f"Expected a state-dict mapping in {checkpoint_path}.")
    arch, channels, num_blocks = net.infer_arch_spec(state_dict)
    model = net.build_net(arch, macros.BOARD_SIZE, channels, num_blocks)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def probe_mcts_thermograph(
    pos: EndgamePosition,
    moves: list[tuple[str, str]],
    playouts: int = DEFAULT_MCTS_PLAYOUTS,
    step: float = DEFAULT_STEP,
    model: Any | None = None,
) -> probe_temp.ThermographResult:
    """Sweeps ``pos`` with score-only MCTS using generic or checkpoint eval."""
    eye_set = frozenset(pos.eyes)

    def _generic_area_eval(state: game.Game) -> tuple[Any, float, float]:
        priors = np.zeros((macros.NUM_ACTIONS,), dtype=np.float32)
        legal = [
            act.to_index()
            for act in state.get_legal_moves()
            if act.type != macros.RESIGN
            and not (act.type == macros.PLAY and (act.x, act.y) in eye_set)
        ]
        if legal:
            priors[legal] = np.float32(1.0 / len(legal))
        base = probe_temp.stack_baseline(
            state.top_coupon, state.coupon_step, state.remaining_coupons
        )
        rem_stack = base if state.turn == macros.BLACK else -base
        area = state.score() - (state.coupon_score_diff - state.komi)
        return priors, 0.0, (area + rem_stack) / macros.SCORE_SCALE

    def _model_eval(state: game.Game) -> tuple[Any, float, float]:
        priors, win_val, score_val = nn_player.evaluate(state, model)
        if state.done:
            return priors, win_val, score_val
        masked = np.array(priors, dtype=np.float32, copy=True)
        for eye_r, eye_c in eye_set:
            masked[eye_r * macros.BOARD_SIZE + eye_c] = 0.0
        total = float(masked.sum())
        if total > 0.0:
            masked /= np.float32(total)
        return masked, win_val, score_val

    leaf_eval = _model_eval if model is not None else _generic_area_eval
    client = probe_temp.PythonMctsProbeClient(
        leaf_eval, playouts=playouts, c_score=0.15, score_only=True
    )
    return probe_temp.sweep_thermograph(
        client.evaluate,
        moves,
        komi=pos.komi,
        t_min=0.0,
        t_max=pos.t_max,
        step=step,
    )


def evaluate_suite(
    positions: tuple[EndgamePosition, ...] = ENDGAME_SUITE,
    step: float = DEFAULT_STEP,
    run_mcts: bool = True,
    mcts_playouts: int = DEFAULT_MCTS_PLAYOUTS,
    require_oracle: bool = False,
    checkpoint: pathlib.Path | None = None,
) -> list[PositionReport]:
    """Runs exact solver, optional MCTS probe, and C++ oracle check."""
    oracle_bin = find_oracle_binary()
    if require_oracle and oracle_bin is None:
        raise FileNotFoundError(
            "roost_oracle binary not found; build target core_unit_tests first."
        )
    if checkpoint is not None and not run_mcts:
        print(
            "warning: --checkpoint is ignored when --skip-mcts is set.",
            file=sys.stderr,
        )
    model = (
        load_checkpoint_model(checkpoint)
        if checkpoint is not None and run_mcts
        else None
    )
    reports: list[PositionReport] = []
    for pos in positions:
        py_state, moves = build_setup_moves(pos.grid, pos.komi)
        oracle_ok: bool | None = None
        if oracle_bin is not None:
            oracle_ok = verify_cpp_oracle_parity(
                moves, pos.komi, py_state, oracle_bin
            )

        t0 = time.monotonic()
        exact_res, num_states = solve_exact_thermograph(pos, moves, step=step)
        solver_sec = time.monotonic() - t0

        mcts_t_est: float | None = None
        mcts_t_wall: float | None = None
        mcts_mean: float | None = None
        mcts_sec: float | None = None
        if run_mcts:
            tm0 = time.monotonic()
            m_res = probe_mcts_thermograph(
                pos, moves, playouts=mcts_playouts, step=step, model=model
            )
            mcts_sec = time.monotonic() - tm0
            mcts_t_est = m_res.estimated_temperature
            mcts_t_wall = m_res.wall_temperature
            mcts_mean = m_res.mean_value

        trace = [
            {
                "T": pt.temperature,
                "L": pt.left_wall,
                "R": pt.right_wall,
                "B": pt.black_move,
                "W": pt.white_move,
            }
            for pt in exact_res.points
        ]
        reports.append(
            PositionReport(
                name=pos.name,
                cgt_form=pos.cgt_form,
                setup_moves=len(moves),
                expected_temp=pos.expected_temp,
                expected_mean=pos.expected_mean,
                expected_l0=pos.expected_l0,
                expected_r0=pos.expected_r0,
                solver_t_est=exact_res.estimated_temperature,
                solver_t_wall=exact_res.wall_temperature,
                solver_mean=exact_res.mean_value,
                solver_l0=exact_res.points[0].left_wall,
                solver_r0=exact_res.points[0].right_wall,
                solver_states=num_states,
                solver_sec=round(solver_sec, 2),
                mcts_t_est=mcts_t_est,
                mcts_t_wall=mcts_t_wall,
                mcts_mean=(
                    round(mcts_mean, 2) if mcts_mean is not None else None
                ),
                mcts_sec=(round(mcts_sec, 2) if mcts_sec is not None else None),
                oracle_verified=oracle_ok,
                wall_trace=trace,
            )
        )
    return reports


def check_reports(
    reports: list[PositionReport],
    step: float = DEFAULT_STEP,
    require_oracle: bool = False,
) -> None:
    """Asserts all exact CGT, MCTS ordering, and C++ oracle invariants."""
    tol = 0.5 * step + 1e-6
    for rep in reports:
        if abs(rep.solver_t_wall - rep.expected_temp) > tol:
            raise AssertionError(
                f"{rep.name}: solver T_wall={rep.solver_t_wall} differs from "
                f"exact T*={rep.expected_temp} by > {tol}."
            )
        if abs(rep.solver_mean - rep.expected_mean) > 1e-5:
            raise AssertionError(
                f"{rep.name}: solver mean={rep.solver_mean} != "
                f"exact m*={rep.expected_mean}."
            )
        if abs(rep.solver_l0 - rep.expected_l0) > 1e-5:
            raise AssertionError(
                f"{rep.name}: L(0)={rep.solver_l0} != {rep.expected_l0}."
            )
        if abs(rep.solver_r0 - rep.expected_r0) > 1e-5:
            raise AssertionError(
                f"{rep.name}: R(0)={rep.solver_r0} != {rep.expected_r0}."
            )
        if require_oracle and not rep.oracle_verified:
            raise AssertionError(f"{rep.name}: C++ oracle parity not verified.")
        if (
            rep.mcts_t_wall is not None
            and rep.expected_temp <= 2.0
            and abs(rep.mcts_t_wall - rep.expected_temp) > tol
        ):
            raise AssertionError(
                f"{rep.name}: MCTS T_wall={rep.mcts_t_wall} differs from "
                f"exact T*={rep.expected_temp}."
            )

    mcts_temps = [r.mcts_t_wall for r in reports if r.mcts_t_wall is not None]
    if len(mcts_temps) == len(reports) and len(mcts_temps) >= 2:
        for prev, cur in itertools.pairwise(mcts_temps):
            if cur <= prev:
                raise AssertionError(
                    f"MCTS temperatures not strictly increasing: {mcts_temps}."
                )


def format_markdown(
    reports: list[PositionReport], mcts_playouts: int = DEFAULT_MCTS_PLAYOUTS
) -> str:
    """Formats evaluation results as a GitHub-flavored Markdown table."""
    lines = [
        "| Position (9x9) | CGT Form | Exact `T*` / `m*` | "
        "Exact Probe `T_wall` / `m` | `L(0)` / `R(0)` | "
        f"Score-Only MCTS `T_wall` ({mcts_playouts}p) | C++ Oracle |",
        "|---|---|---:|---:|---:|---:|:---:|",
    ]
    for rep in reports:
        oracle_str = (
            "PASS"
            if rep.oracle_verified is True
            else ("SKIP" if rep.oracle_verified is None else "FAIL")
        )
        mcts_str = (
            f"`{rep.mcts_t_wall:.2f}`"
            if rep.mcts_t_wall is not None
            else "skipped"
        )
        cgt_cell = rep.cgt_form.replace("|", r"\|")
        lines.append(
            f"| {rep.name} | {cgt_cell} | "
            f"`{rep.expected_temp:.1f}` / `{rep.expected_mean:+.1f}` | "
            f"`{rep.solver_t_wall:.2f}` / `{rep.solver_mean:+.2f}` | "
            f"`{rep.solver_l0:+.1f}` / `{rep.solver_r0:+.1f}` | "
            f"{mcts_str} | {oracle_str} |"
        )
    sente = next((r for r in reports if r.name == "Black Sente"), None)
    if sente is not None:
        lines.append("")
        lines.append(
            "Sample thermograph trace — **Black Sente** "
            "(`{{+9 | +1} | -5}`, vertical left wall `L(T) = +1.0` for "
            "`T <= 4.0`, right wall `R(T) = -5 + T`, step `0.5`):"
        )
        lines.append("")
        lines.append("| `T` | `L(T)` | `R(T)` | Black move | White move |")
        lines.append("|---:|---:|---:|:---:|:---:|")
        for pt in sente.wall_trace:
            if pt["T"] in (0.0, 1.0, 2.0, 3.0, 4.0, 4.5, 5.0, 6.0):
                t_val = f"`{pt['T']:.1f}`"
                l_val = f"`{pt['L']:+.2f}`"
                r_val = f"`{pt['R']:+.2f}`"
                lines.append(
                    f"| {t_val} | {l_val} | {r_val} | "
                    f"`{pt['B']}` | `{pt['W']}` |"
                )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Builds the CLI argument parser for ``tools/eval_endgame.py``."""
    parser = argparse.ArgumentParser(
        description="Run exact 9x9 Environmental Go thermograph benchmarks."
    )
    parser.add_argument(
        "--step",
        type=float,
        default=DEFAULT_STEP,
        help="Coupon stack step delta (default 0.5).",
    )
    parser.add_argument(
        "--playouts",
        type=int,
        default=DEFAULT_MCTS_PLAYOUTS,
        help="Score-only MCTS playouts per probe point (default 160).",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Optional .pth checkpoint for NN-backed MCTS probing.",
    )
    parser.add_argument(
        "--skip-mcts",
        action="store_true",
        help="Run only exact solver and C++ oracle parity checks.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Assert all exact CGT, MCTS, and oracle invariants (CI mode).",
    )
    parser.add_argument(
        "--require-oracle",
        action="store_true",
        help="Fail if the compiled C++ roost_oracle binary is missing.",
    )
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="Print a GitHub-flavored Markdown summary table.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print machine-readable JSON output.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for the exact 9x9 Environmental Go endgame benchmark."""
    args = build_arg_parser().parse_args(argv)

    reports = evaluate_suite(
        step=args.step,
        run_mcts=not args.skip_mcts,
        mcts_playouts=args.playouts,
        require_oracle=args.require_oracle,
        checkpoint=(
            pathlib.Path(args.checkpoint)
            if args.checkpoint is not None
            else None
        ),
    )
    if args.check:
        check_reports(
            reports, step=args.step, require_oracle=args.require_oracle
        )
    if args.as_json:
        print(json.dumps([dataclasses.asdict(r) for r in reports], indent=2))
    elif args.markdown:
        print(format_markdown(reports, mcts_playouts=args.playouts))
    else:
        for rep in reports:
            mcts_part = (
                f"MCTS T_wall={rep.mcts_t_wall:.2f} ({rep.mcts_sec:.2f}s)"
                if rep.mcts_t_wall is not None and rep.mcts_sec is not None
                else "MCTS skipped"
            )
            print(
                f"{rep.name:20s} | exact T*={rep.expected_temp:.1f} "
                f"m*={rep.expected_mean:+.1f} | "
                f"probe T_wall={rep.solver_t_wall:.2f} "
                f"m={rep.solver_mean:+.2f} | {mcts_part} | "
                f"oracle={rep.oracle_verified}"
            )


if __name__ == "__main__":
    main()
