"""Environmental Go temperature probing and thermograph wall estimator."""

import argparse
from collections.abc import Callable
import contextlib
import dataclasses
import json
import math
import shlex
import subprocess
from typing import Any

import game
import macros
import mcts_player

EvalCallback = Callable[
    [list[tuple[str, str]], float, game.CouponConfig, str],
    tuple[str, float, float],
]


@dataclasses.dataclass(frozen=True)
class ProbePoint:
    """Single temperature sample along an Environmental Go thermograph."""

    temperature: float
    top_coupon: float
    num_coupons: int
    baseline: float
    black_move: str
    white_move: str
    black_score_raw: float
    white_score_raw: float
    left_wall: float
    right_wall: float
    black_took_coupon: bool
    white_took_coupon: bool


@dataclasses.dataclass(frozen=True)
class ThermographResult:
    """Aggregated temperature estimates and thermograph walls across T."""

    points: list[ProbePoint]
    black_temperature: float
    white_temperature: float
    estimated_temperature: float
    mean_value: float
    wall_temperature: float = 0.0


def stack_baseline(
    top_coupon: float,
    coupon_step: float,
    num_coupons: int,
) -> float:
    """Computes exact alternating-sum value of an arithmetic coupon stack.

    Returns the first-mover advantage of the coupon stack alone:
    ``T / 2`` for even-length full stacks and ``(T + delta) / 2`` for
    odd-length full stacks.

    Args:
        top_coupon: Face value of the top coupon (``>= 0``).
        coupon_step: Decrement per taken coupon (``>= 0``).
        num_coupons: Number of coupons in ``[0, macros.MAX_COUPONS]``.

    Returns:
        Exact alternating sum from the first mover's perspective.

    Raises:
        ValueError: If any argument is non-finite or out of bounds.
    """
    if (
        not math.isfinite(top_coupon)
        or top_coupon < 0.0
        or not math.isfinite(coupon_step)
        or coupon_step < 0.0
        or not 0 <= num_coupons <= macros.MAX_COUPONS
    ):
        raise ValueError(
            f"Invalid coupon stack: top={top_coupon}, step={coupon_step}, "
            f"count={num_coupons}."
        )
    total = 0.0
    cur = top_coupon
    sign = 1.0
    for _ in range(num_coupons):
        total += sign * cur
        cur = max(0.0, cur - coupon_step)
        sign = -sign
    return total


def build_stack_for_temperature(
    temperature: float,
    step: float = 0.5,
) -> game.CouponConfig:
    """Constructs a full descending coupon stack from ``temperature`` to ~0.

    Args:
        temperature: Desired starting stack height ``T >= 0``.
        step: Coupon decrement ``delta > 0`` (default ``0.5``).

    Returns:
        Full descending ``CouponConfig`` with ``count = round(T / step)``.

    Raises:
        ValueError: If ``temperature < 0``, ``step <= 0``, or ``count`` exceeds
            ``macros.MAX_COUPONS``.
    """
    if (
        not math.isfinite(temperature)
        or temperature < 0.0
        or not math.isfinite(step)
        or step <= 0.0
    ):
        raise ValueError(
            f"Invalid temperature/step: temperature={temperature}, step={step}."
        )
    if temperature <= 1e-6:
        return game.CouponConfig(
            top_coupon=0.0, coupon_step=step, num_coupons=0
        )
    count = round(temperature / step)
    if count > macros.MAX_COUPONS:
        raise ValueError(
            f"Stack count {count} for T={temperature}, step={step} exceeds "
            f"MAX_COUPONS={macros.MAX_COUPONS}."
        )
    top = round(count * step, 6)
    return game.CouponConfig(
        top_coupon=top, coupon_step=step, num_coupons=count
    )


def _normalize_color(color: str) -> str:
    """Normalizes a color string to ``'b'`` or ``'w'``."""
    lower = color.strip().lower()
    if lower in {"b", "black"}:
        return "b"
    if lower in {"w", "white"}:
        return "w"
    raise ValueError(f"Invalid color: {color!r}")


def prepare_probe_setup(
    moves: list[tuple[str, str]],
    komi: float,
    coupon_config: game.CouponConfig,
    side_to_move: str,
) -> tuple[float, game.CouponConfig, list[tuple[str, str]]]:
    """Prepares legal move history, komi, and stack for either side to move.

    When ``side_to_move`` differs from the natural turn after replaying
    ``moves``, inserts one turn-flipping ``COUPON`` move:
      - If ``coupon_config.num_coupons == 0``, prepends a single ``0.0``-value
        dummy coupon (keeping ``komi`` unchanged and leaving ``passes == 0``
        and ``remaining_coupons == 0`` so ``PASS`` requires two consecutive
        passes to end the game).
      - Otherwise, prepends one extra coupon ``T + step`` onto the stack and
        adjusts ``komi`` by ``+(T + step)`` (Black) or ``-(T + step)`` (White).

    After that dummy ``COUPON`` move, the current board, turn, remaining
    coupon stack, ``passes == 0``, NN off-board lead channel
    ``coupon_score_diff - komi``, MCTS score reconstruction, and final score
    match starting directly with ``side_to_move`` on ``coupon_config`` (while
    ``prev_board`` shifts to ``board`` and simple ko is cleared).

    Args:
        moves: Alternating board-play setup moves ``[(color, gtp_coord), ...]``
            starting from Black. Must contain only valid board coordinates (not
            ``PASS``, ``COUPON``, or ``RESIGN``).
        komi: Base komi for the target position.
        coupon_config: Target coupon stack at the probed state.
        side_to_move: ``'b'`` or ``'w'`` to evaluate.

    Returns:
        Tuple of ``(adjusted_komi, setup_coupon_config, setup_moves)``.

    Raises:
        ValueError: If ``komi`` is non-finite, ``moves`` does not alternate
            starting from Black, contains non-board moves
            (``PASS``/``COUPON``/``RESIGN``) or invalid coordinates, or if
            adding a turn-flipping coupon exceeds ``macros.MAX_COUPONS``.
    """
    if not math.isfinite(komi):
        raise ValueError(f"komi must be finite, got {komi}.")
    target_side = _normalize_color(side_to_move)
    setup_moves: list[tuple[str, str]] = []
    expected_turn = "b"
    for raw_color, raw_move in moves:
        color = _normalize_color(raw_color)
        if color != expected_turn:
            raise ValueError(
                f"Expected {expected_turn} move at ply {len(setup_moves)}, "
                f"got {color}."
            )
        parsed_action = gtp_move_to_action(color, raw_move)
        if parsed_action.type != macros.PLAY:
            raise ValueError(
                "Setup moves must be board PLAY coordinates, "
                f"got {raw_move!r} at ply {len(setup_moves)}."
            )
        setup_moves.append((color, action_to_gtp_token(parsed_action)))
        expected_turn = "w" if expected_turn == "b" else "b"

    if target_side == expected_turn:
        return komi, coupon_config, setup_moves

    if coupon_config.num_coupons == 0:
        zero_cfg = game.CouponConfig(
            top_coupon=0.0,
            coupon_step=coupon_config.coupon_step,
            num_coupons=1,
        )
        setup_moves.append((expected_turn, "COUPON"))
        return komi, zero_cfg, setup_moves

    if coupon_config.num_coupons + 1 > macros.MAX_COUPONS:
        raise ValueError(
            "Cannot flip turn with dummy coupon: stack count + 1 exceeds "
            f"MAX_COUPONS={macros.MAX_COUPONS}."
        )
    dummy_top = round(coupon_config.top_coupon + coupon_config.coupon_step, 6)
    augmented_cfg = game.CouponConfig(
        top_coupon=dummy_top,
        coupon_step=coupon_config.coupon_step,
        num_coupons=coupon_config.num_coupons + 1,
    )
    adjusted_komi = (
        komi + dummy_top if expected_turn == "b" else komi - dummy_top
    )
    setup_moves.append((expected_turn, "COUPON"))
    return adjusted_komi, augmented_cfg, setup_moves


def parse_eval_state_response(payload: str) -> tuple[str, float, float]:
    """Parses GTP ``eval_state`` payload into ``(best_move, winrate, score)``.

    Args:
        payload: Response body after ``'= '`` from GTP ``eval_state``.

    Returns:
        Tuple of ``(best_move_upper, winrate, score_mean)``.

    Raises:
        ValueError: If the payload does not match the expected key-value format.
    """
    tokens = payload.strip().split()
    if (
        len(tokens) != 6
        or tokens[0].lower() != "winrate"
        or tokens[2].lower() != "score_mean"
        or tokens[4].lower() != "best_move"
    ):
        raise ValueError(f"Malformed eval_state response: {payload!r}")
    winrate = float(tokens[1])
    score_mean = float(tokens[3])
    best_move = tokens[5].upper()
    if not math.isfinite(winrate) or not math.isfinite(score_mean):
        raise ValueError(f"Non-finite eval_state values: {payload!r}")
    return best_move, winrate, score_mean


def gtp_move_to_action(color: str, move_token: str) -> game.Action:
    """Converts a GTP color and move token into a Python ``game.Action``."""
    color_id = macros.BLACK if _normalize_color(color) == "b" else macros.WHITE
    token = move_token.strip().lower()
    if token == "pass":
        return game.Action(color_id, macros.PASS)
    if token == "coupon":
        return game.Action(color_id, macros.COUPON)
    if token == "resign":
        return game.Action(color_id, macros.RESIGN)
    if len(token) != 2:
        raise ValueError(f"Invalid GTP coordinate: {move_token!r}")
    col_ch, row_ch = token[0], token[1]
    if (
        col_ch < "a"
        or col_ch > "j"
        or col_ch == "i"
        or not "1" <= row_ch <= "9"
    ):
        raise ValueError(f"Out-of-range GTP coordinate: {move_token!r}")
    row = macros.BOARD_SIZE - int(row_ch)
    col = (ord(col_ch) - ord("a")) if col_ch < "i" else (ord(col_ch) - ord("b"))
    return game.Action(color_id, macros.PLAY, x=row, y=col)


def action_to_gtp_token(action: game.Action) -> str:
    """Formats a Python ``game.Action`` as a GTP move token."""
    if action.type == macros.PASS:
        return "PASS"
    if action.type == macros.COUPON:
        return "COUPON"
    if action.type == macros.RESIGN:
        return "RESIGN"
    if (
        action.type != macros.PLAY
        or action.x is None
        or action.y is None
        or not 0 <= action.x < macros.BOARD_SIZE
        or not 0 <= action.y < macros.BOARD_SIZE
    ):
        raise ValueError(f"Invalid PLAY action coordinates: {action}")
    col_skip = 1 if action.y >= 8 else 0
    col_ch = chr(ord("A") + action.y + col_skip)
    row_num = macros.BOARD_SIZE - action.x
    return f"{col_ch}{row_num}"


# Keep in sync with kMaxSearchThreads in cpp/src/include/player/MCTS_defs.h.
MAX_GTP_THREADS: int = 64


def validate_gtp_threads(threads: int | None) -> int | None:
    """Checks optional GTP thread count is in ``[1, MAX_GTP_THREADS]``."""
    if threads is None:
        return None
    if isinstance(threads, bool) or not 1 <= threads <= MAX_GTP_THREADS:
        raise ValueError(
            f"--threads must be in [1, {MAX_GTP_THREADS}], got {threads}."
        )
    return threads


def append_gtp_threads(
    command: list[str] | str, threads: int | None
) -> list[str]:
    """Splits a GTP engine command and appends ``--threads`` when set."""
    argv = shlex.split(command) if isinstance(command, str) else list(command)
    validated = validate_gtp_threads(threads)
    if validated is None:
        return argv
    return [*argv, "--threads", str(validated)]


class GtpProbeClient:
    """GTP v2 client for probing a Roost Environmental Go engine."""

    def __init__(
        self,
        command: list[str] | str | None = None,
        stdin_stream: Any = None,
        stdout_stream: Any = None,
    ) -> None:
        self._stack = contextlib.ExitStack()
        self._proc: subprocess.Popen[str] | None = None
        if command is not None:
            argv = (
                shlex.split(command)
                if isinstance(command, str)
                else list(command)
            )
            self._proc = self._stack.enter_context(
                subprocess.Popen(
                    argv,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    bufsize=1,
                )
            )
            self._in = self._proc.stdin
            self._out = self._proc.stdout
        else:
            if stdin_stream is None or stdout_stream is None:
                raise ValueError(
                    "Provide either command or (stdin_stream, stdout_stream)."
                )
            self._in = stdin_stream
            self._out = stdout_stream

    def __enter__(self) -> "GtpProbeClient":
        return self

    def __exit__(self, *unused_exc: Any) -> None:
        del unused_exc
        self.close()

    def send_command(self, command: str) -> str:
        """Sends one GTP command and returns the response payload."""
        if self._in is None or self._out is None:
            raise RuntimeError("GTP client streams are closed.")
        try:
            self._in.write(command.strip() + "\n")
            self._in.flush()
            lines: list[str] = []
            while True:
                line = self._out.readline()
                if line == "":
                    raise RuntimeError(
                        f"Unexpected EOF from GTP engine after {command!r}."
                    )
                stripped = line.rstrip("\r\n")
                if stripped == "":
                    if lines:
                        break
                    continue
                lines.append(stripped)
        except OSError as exc:
            raise RuntimeError(f"GTP I/O error on {command!r}: {exc}") from exc
        header = lines[0]
        if header.startswith("?"):
            raise RuntimeError(f"GTP error for {command!r}: {header}")
        if not header.startswith("="):
            raise RuntimeError(f"Malformed GTP response: {header!r}")
        first_body = header[1:].strip()
        if len(lines) == 1:
            return first_body
        return "\n".join([first_body, *lines[1:]]).strip()

    def evaluate(
        self,
        moves: list[tuple[str, str]],
        komi: float,
        coupon_config: game.CouponConfig,
        side_to_move: str,
    ) -> tuple[str, float, float]:
        """Evaluates a position at ``coupon_config`` via GTP ``eval_state``."""
        adj_komi, setup_cfg, setup_moves = prepare_probe_setup(
            moves, komi, coupon_config, side_to_move
        )
        self.send_command("clear_board")
        self.send_command(f"komi {adj_komi:.8g}")
        self.send_command(
            f"set_coupons {setup_cfg.top_coupon:.8g} "
            f"{setup_cfg.coupon_step:.8g} {setup_cfg.num_coupons}"
        )
        for color, move_tok in setup_moves:
            self.send_command(f"play {color} {move_tok}")
        payload = self.send_command("eval_state")
        return parse_eval_state_response(payload)

    def close(self) -> None:
        """Cleanly terminates a managed GTP subprocess."""
        if self._proc is not None:
            if self._in is not None:
                with contextlib.suppress(
                    BrokenPipeError, RuntimeError, OSError, ValueError
                ):
                    if self._proc.poll() is None:
                        self._in.write("quit\n")
                        self._in.flush()
                with contextlib.suppress(
                    BrokenPipeError, RuntimeError, OSError, ValueError
                ):
                    self._in.close()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
            with contextlib.suppress(BrokenPipeError, OSError):
                self._stack.close()
            self._proc = None
        self._in = None
        self._out = None


class PythonMctsProbeClient:
    """In-process probe adapter wrapping a Python ``mcts_player.MCTSPlayer``."""

    def __init__(
        self,
        evaluator: Callable[[game.Game], mcts_player.EvaluatorOutput],
        playouts: int = 200,
        c_score: float = 1.0,
        score_only: bool = True,
    ) -> None:
        self._evaluator = evaluator
        self._playouts = playouts
        self._c_score = c_score
        self._score_only = score_only

    def evaluate(
        self,
        moves: list[tuple[str, str]],
        komi: float,
        coupon_config: game.CouponConfig,
        side_to_move: str,
    ) -> tuple[str, float, float]:
        """Runs deterministic MCTS on the prepared Environmental Go state."""
        adj_komi, setup_cfg, setup_moves = prepare_probe_setup(
            moves, komi, coupon_config, side_to_move
        )
        state = game.Game(
            board_size=macros.BOARD_SIZE,
            handi=0,
            komi=adj_komi,
            gui=False,
            coupon_config=setup_cfg,
        )
        for color, move_tok in setup_moves:
            state.move(gtp_move_to_action(color, move_tok))
        if state.done:
            winrate = 0.5
            if state.winner == macros.BLACK:
                winrate = 1.0
            elif state.winner == macros.WHITE:
                winrate = 0.0
            return "NONE", winrate, state.score()
        player_color = (
            macros.BLACK
            if _normalize_color(side_to_move) == "b"
            else macros.WHITE
        )
        searcher = mcts_player.MCTSPlayer(
            macros.BOARD_SIZE,
            player_color,
            self._evaluator,
            playouts=self._playouts,
            c_score=self._c_score,
            eval_mode=True,
            score_only=self._score_only,
        )
        best_action = searcher.get_move(state)
        assert searcher.last_root is not None
        winrate = (searcher.last_root.mean_win() + 1.0) / 2.0
        score_mean = searcher.last_root.mean_score()
        return action_to_gtp_token(best_action), winrate, score_mean


def _effective_swing(pt: ProbePoint) -> float:
    """Returns effective coupon swing ``2 * baseline`` (or ``temperature``)."""
    return 2.0 * pt.baseline if pt.num_coupons > 0 else pt.temperature


def estimate_switch_temperature(points: list[ProbePoint], side: str) -> float:
    """Estimates temperature ``T*`` where ``side`` switches to ``COUPON``.

    Brackets the switch using the effective stack swing ``2 * baseline`` at
    each grid point so discrete odd-stack parity stays within ``+-step``.

    Args:
        points: Probe samples sorted by ascending ``temperature``.
        side: ``'b'`` for Black or ``'w'`` for White.

    Returns:
        Midpoint between the effective swings of the highest board-play point
        and the next higher coupon-play point (or the clamped endpoint).

    Raises:
        ValueError: If ``points`` is empty or ``side`` is invalid.
    """
    if not points:
        raise ValueError("Cannot estimate temperature from empty probe points.")
    norm_side = _normalize_color(side)
    ordered = sorted(points, key=lambda pt: pt.temperature)
    took_flags = [
        pt.black_took_coupon if norm_side == "b" else pt.white_took_coupon
        for pt in ordered
    ]

    # Walk down from the hottest probe point to find the highest temperature
    # where the player still prefers a board move over COUPON.
    highest_board_idx = -1
    for idx in range(len(ordered) - 1, -1, -1):
        if not took_flags[idx]:
            highest_board_idx = idx
            break

    if highest_board_idx == -1:
        return ordered[0].temperature
    if highest_board_idx == len(ordered) - 1:
        return ordered[-1].temperature
    return round(
        0.5
        * (
            _effective_swing(ordered[highest_board_idx])
            + _effective_swing(ordered[highest_board_idx + 1])
        ),
        6,
    )


def estimate_wall_temperature(
    points: list[ProbePoint],
    tol: float = 1e-3,
    min_open_pairs: int = 1,
) -> float:
    """Estimates CGT temperature from thermograph wall convergence.

    Uses the consecutive-pair averaged wall gap
    ``0.5 * ((L_i - R_i) + (L_{i-1} - R_{i-1}))`` so discrete finite-step mast
    oscillations (where ``L(T) = R(T - step)`` and ``R(T) = L(T - step)``
    alternate around the mast mean) cancel cleanly above the mast.

    Args:
        points: Probe samples across temperature ``T``.
        tol: Non-negative threshold above which walls are considered open.
        min_open_pairs: Consecutive open pairs required before marking walls
            open (values ``>= 2`` ignore isolated noise spikes on a mast).

    Returns:
        Midpoint between the effective swings of the highest open-wall sample
        and the next higher sample (or the clamped endpoint when walls are
        already closed at ``t_min`` or remain open at ``t_max``).

    Raises:
        ValueError: If ``points`` is empty, ``tol`` is invalid, or
            ``min_open_pairs < 1``.
    """
    if not points:
        raise ValueError(
            "Cannot estimate wall temperature from empty probe points."
        )
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError(f"Invalid tolerance: {tol}.")
    if min_open_pairs < 1:
        raise ValueError(f"min_open_pairs must be >= 1, got {min_open_pairs}.")
    ordered = sorted(points, key=lambda pt: pt.temperature)
    if len(ordered) == 1:
        return ordered[0].temperature
    gaps = [pt.left_wall - pt.right_wall for pt in ordered]

    highest_open_idx = -1
    open_run = 0
    for idx in range(len(ordered) - 1, 0, -1):
        if 0.5 * (gaps[idx] + gaps[idx - 1]) > tol:
            open_run += 1
            if open_run >= min_open_pairs:
                top_idx = idx + min_open_pairs - 1
                odd_pre_switch = ordered[top_idx].num_coupons % 2 == 1 and not (
                    ordered[top_idx].black_took_coupon
                    or ordered[top_idx].white_took_coupon
                )
                highest_open_idx = (
                    top_idx
                    if (gaps[top_idx] > tol or odd_pre_switch)
                    else top_idx - 1
                )
                break
        else:
            open_run = 0
    if (
        highest_open_idx == -1
        and min_open_pairs == 1
        and gaps[0] > tol
        and not (ordered[0].black_took_coupon and ordered[0].white_took_coupon)
    ):
        highest_open_idx = 0

    if highest_open_idx == -1:
        return ordered[0].temperature
    if highest_open_idx == len(ordered) - 1:
        return ordered[-1].temperature
    return round(
        0.5
        * (
            _effective_swing(ordered[highest_open_idx])
            + _effective_swing(ordered[highest_open_idx + 1])
        ),
        6,
    )


def _validate_temp_range(t_min: float, t_max: float, step: float) -> None:
    """Validates finite temperature sweep/search bounds and positive step."""
    if not all(math.isfinite(val) for val in (t_min, t_max, step)):
        raise ValueError(
            f"Non-finite range: t_min={t_min}, t_max={t_max}, step={step}."
        )
    if t_min < 0.0 or t_max < t_min or step <= 0.0:
        raise ValueError(
            f"Invalid range: t_min={t_min}, t_max={t_max}, step={step}."
        )
    if not math.isfinite(t_max / step):
        raise ValueError(
            f"Range overflows step grid: t_max={t_max}, step={step}."
        )


def sweep_thermograph(
    evaluator: EvalCallback,
    moves: list[tuple[str, str]],
    komi: float = 0.0,
    t_min: float = 0.0,
    t_max: float = 12.0,
    step: float = 0.5,
    wall_tol: float = 1e-3,
    wall_min_open_pairs: int = 1,
) -> ThermographResult:
    """Sweeps stack height ``T`` to estimate temperature and thermograph walls.

    Computes baseline-adjusted walls at each temperature ``T``:
      - ``L(T) = score_black(T) - stack_baseline(T, step, count)``
      - ``R(T) = score_white(T) + stack_baseline(T, step, count)``

    Uses ``min(black_temperature, white_temperature)`` for the combined
    switch-point estimate (avoiding upward bias on single-sente indifference
    plateaus) and also computes ``wall_temperature`` from wall convergence
    (which additionally detects double-sente or canceling sums where both sides
    have score-tied moves above ``T*``).

    Args:
        evaluator: Callable ``(moves, komi, coupon_config, side) ->
            (best_move, winrate, score_mean)``.
        moves: Setup move list ``[(color, gtp_move), ...]``.
        komi: Base komi for the target position.
        t_min: Minimum starting stack height (``>= 0``).
        t_max: Maximum starting stack height (``>= t_min``).
        step: Coupon decrement ``delta > 0`` (default ``0.5``).
        wall_tol: Wall-gap tolerance passed to ``estimate_wall_temperature``.
        wall_min_open_pairs: Consecutive open pairs required to mark walls
            open in ``estimate_wall_temperature``.

    Returns:
        ``ThermographResult`` containing all probe points, Black/White switch
        temperatures, combined estimated temperature, mast mean value, and
        wall-convergence temperature.

    Raises:
        ValueError: If ``komi``, temperature range, ``step``, ``wall_tol``, or
            ``wall_min_open_pairs`` is invalid, or if ``t_max / step`` exceeds
            ``MAX_COUPONS - 1`` (leaving room for a turn-flip dummy coupon).
    """
    if not math.isfinite(komi):
        raise ValueError(f"komi must be finite, got {komi}.")
    if not math.isfinite(wall_tol) or wall_tol < 0.0:
        raise ValueError(f"Invalid wall_tol: {wall_tol}.")
    if wall_min_open_pairs < 1:
        raise ValueError(
            f"wall_min_open_pairs must be >= 1, got {wall_min_open_pairs}."
        )
    _validate_temp_range(t_min, t_max, step)
    k_start = round(t_min / step)
    k_end = round(t_max / step)
    if k_end > macros.MAX_COUPONS - 1:
        raise ValueError(
            f"Stack count {k_end} for t_max={t_max}, step={step} exceeds "
            f"MAX_COUPONS - 1 = {macros.MAX_COUPONS - 1} needed for "
            "both-side turn-flip probing."
        )
    points: list[ProbePoint] = []
    for k in range(k_start, k_end + 1):
        temp = round(k * step, 6)
        cfg = build_stack_for_temperature(temp, step=step)
        base = stack_baseline(cfg.top_coupon, cfg.coupon_step, cfg.num_coupons)

        b_move, _, b_score = evaluator(moves, komi, cfg, "b")
        w_move, _, w_score = evaluator(moves, komi, cfg, "w")

        points.append(
            ProbePoint(
                temperature=temp,
                top_coupon=cfg.top_coupon,
                num_coupons=cfg.num_coupons,
                baseline=base,
                black_move=b_move,
                white_move=w_move,
                black_score_raw=b_score,
                white_score_raw=w_score,
                left_wall=b_score - base,
                right_wall=w_score + base,
                black_took_coupon=(b_move.upper() == "COUPON"),
                white_took_coupon=(w_move.upper() == "COUPON"),
            )
        )

    b_temp = estimate_switch_temperature(points, "b")
    w_temp = estimate_switch_temperature(points, "w")
    wall_temp = estimate_wall_temperature(
        points, tol=wall_tol, min_open_pairs=wall_min_open_pairs
    )
    mast = points[-1]
    mean_val = 0.5 * (mast.left_wall + mast.right_wall)
    return ThermographResult(
        points=points,
        black_temperature=b_temp,
        white_temperature=w_temp,
        estimated_temperature=min(b_temp, w_temp),
        mean_value=mean_val,
        wall_temperature=wall_temp,
    )


def binary_search_temperature(
    evaluator: EvalCallback,
    moves: list[tuple[str, str]],
    komi: float = 0.0,
    side_to_move: str = "b",
    t_min: float = 0.0,
    t_max: float = 15.0,
    step: float = 0.5,
) -> float:
    """Binary-searches the discrete stack grid for ``side_to_move``'s ``T*``.

    Assumes taking ``COUPON`` is monotonic in stack height ``T`` (when
    ``COUPON`` is preferred at ``T``, it stays preferred for higher ``T``).
    On the uniform stack grid, the effective-swing midpoint
    ``0.5 * (2 * base(lo) + 2 * base(hi))`` simplifies to ``hi * step``,
    which keeps odd-stack parity error within ``+-step``. For noisy
    evaluators or non-monotonic win-rate utilities, prefer
    ``sweep_thermograph`` with a score-only engine.

    Args:
        evaluator: Probe callback returning ``(best_move, winrate, score)``.
        moves: Setup move list ``[(color, gtp_move), ...]``.
        komi: Base komi for the target position.
        side_to_move: ``'b'`` or ``'w'``.
        t_min: Lower bound temperature (``>= 0``).
        t_max: Upper bound temperature (``>= t_min``).
        step: Coupon stack step size ``delta > 0``.

    Returns:
        Estimated switching temperature ``T*`` within ``+-step``.

    Raises:
        ValueError: If ``komi``, range, or ``step`` is invalid.
    """
    if not math.isfinite(komi):
        raise ValueError(f"komi must be finite, got {komi}.")
    norm_side = _normalize_color(side_to_move)
    _validate_temp_range(t_min, t_max, step)
    lo = round(t_min / step)
    hi = round(t_max / step)

    def _takes_coupon(grid_idx: int) -> bool:
        """Returns True if ``evaluator`` chooses COUPON at ``grid_idx``."""
        if grid_idx <= 0:
            return False
        cfg = build_stack_for_temperature(round(grid_idx * step, 6), step=step)
        move_tok, _, _ = evaluator(moves, komi, cfg, norm_side)
        return move_tok.upper() == "COUPON"

    if lo > 0 and _takes_coupon(lo):
        return round(lo * step, 6)
    if not _takes_coupon(hi):
        return round(hi * step, 6)

    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _takes_coupon(mid):
            hi = mid
        else:
            lo = mid
    # On the uniform grid, 0.5 * (2 * base(lo) + 2 * base(hi)) == hi * step.
    return round(hi * step, 6)


def parse_move_list(moves_str: str) -> list[tuple[str, str]]:
    """Parses comma-separated moves like ``'B D4, W E5'`` into tuples."""
    result: list[tuple[str, str]] = []
    if not moves_str.strip():
        return result
    for raw_item in moves_str.split(","):
        parts = raw_item.strip().split()
        if not parts:
            continue
        if len(parts) != 2:
            raise ValueError(f"Expected '<color> <move>', got {raw_item!r}.")
        result.append((_normalize_color(parts[0]), parts[1].upper()))
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    """Builds the CLI argument parser for ``probe_temp.py``."""
    parser = argparse.ArgumentParser(
        description=(
            "Estimate Environmental Go position temperature & thermograph."
        )
    )
    parser.add_argument(
        "--engine-cmd",
        required=True,
        help=(
            "Command line to launch GTP engine "
            "(e.g. './roost gtp m.pt 200 --score-only')."
        ),
    )
    parser.add_argument(
        "--moves",
        default="",
        help="Comma-separated setup moves, e.g. 'B D4, W E5'.",
    )
    parser.add_argument("--komi", type=float, default=7.5)
    parser.add_argument("--t-min", type=float, default=0.0)
    parser.add_argument("--t-max", type=float, default=15.0)
    parser.add_argument("--step", type=float, default=0.5)
    parser.add_argument(
        "--wall-tol",
        type=float,
        default=1e-3,
        help="Wall-gap threshold for estimate_wall_temperature (default 1e-3).",
    )
    parser.add_argument(
        "--wall-min-open-pairs",
        type=int,
        default=1,
        help="Consecutive open wall pairs needed to ignore mast noise.",
    )
    parser.add_argument(
        "--binary-search",
        action="store_true",
        help="Use fast binary search for switch temperatures instead of sweep.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Optional search threads forwarded to roost gtp (1..64).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for GTP temperature probing and thermography."""
    args = build_arg_parser().parse_args(argv)
    try:
        engine_cmd = append_gtp_threads(args.engine_cmd, args.threads)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    moves = parse_move_list(args.moves)
    with GtpProbeClient(command=engine_cmd) as client:
        if args.binary_search:
            b_temp = binary_search_temperature(
                client.evaluate,
                moves,
                komi=args.komi,
                side_to_move="b",
                t_min=args.t_min,
                t_max=args.t_max,
                step=args.step,
            )
            w_temp = binary_search_temperature(
                client.evaluate,
                moves,
                komi=args.komi,
                side_to_move="w",
                t_min=args.t_min,
                t_max=args.t_max,
                step=args.step,
            )
            est = min(b_temp, w_temp)
            if args.as_json:
                print(
                    json.dumps(
                        {
                            "black_temperature": b_temp,
                            "white_temperature": w_temp,
                            "estimated_temperature": est,
                        },
                        indent=2,
                    )
                )
            else:
                print(
                    f"Estimated temperature: {est:.2f} "
                    f"(Black={b_temp:.2f}, White={w_temp:.2f})"
                )
            return

        result = sweep_thermograph(
            client.evaluate,
            moves,
            komi=args.komi,
            t_min=args.t_min,
            t_max=args.t_max,
            step=args.step,
            wall_tol=args.wall_tol,
            wall_min_open_pairs=args.wall_min_open_pairs,
        )
        if args.as_json:
            print(json.dumps(dataclasses.asdict(result), indent=2))
            return
        print(
            f"Estimated temperature: {result.estimated_temperature:.2f} "
            f"(Black={result.black_temperature:.2f}, "
            f"White={result.white_temperature:.2f}, "
            f"wall={result.wall_temperature:.2f}), "
            f"mean={result.mean_value:+.2f}"
        )
        print("   T |  L(T)  |  R(T)  | B_move | W_move")
        for pt in result.points:
            print(
                f"{pt.temperature:4.1f} | {pt.left_wall:+6.2f} | "
                f"{pt.right_wall:+6.2f} | {pt.black_move:6s} | {pt.white_move}"
            )


if __name__ == "__main__":
    main()
