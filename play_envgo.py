"""Interactive live Environmental Go board display and coupon stack panel.

Provides both:
  1. A live terminal board + coupon stack panel (default, zero extra deps).
  2. A live clickable local web Goban + coupon stack panel (``--web``).

Works with either a compiled C++ GTP engine (``--engine-cmd``) or an in-process
Python MCTS player (default when ``--engine-cmd`` is omitted).
"""

import argparse
import contextlib
import dataclasses
import http.server
import json
import math
import os
import pathlib
import shlex
import socket
import sys
import threading
from typing import Any
import urllib.parse

import game
import macros
import mcts_player
import probe_temp

_STAR_POINTS = frozenset({(2, 2), (2, 6), (4, 4), (6, 2), (6, 6)})
_HTML_PATH = pathlib.Path(__file__).with_name("envgo_board.html")
_MAX_BODY_BYTES = 65536
_COUPON_ZERO_SNAP_EPS = 1e-4
_REQUEST_TIMEOUT_SEC = 10.0
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})
_WILDCARD_HOSTS = frozenset({"0.0.0.0", "::", ""})


@dataclasses.dataclass(frozen=True)
class EvalSnapshot:
    """Latest engine evaluation summary for the live panel."""

    winrate: float
    score_mean: float
    best_move: str


def _fmt_num(value: float) -> str:
    """Formats a float cleanly without trailing zeros or ``-0``."""
    if abs(value) < 1e-6:
        return "0"
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    return "0" if text in {"", "-0"} else text


def _fmt_signed(value: float) -> str:
    """Formats a signed float cleanly without ``+0`` or ``-0``."""
    mag = _fmt_num(abs(value))
    if mag == "0":
        return "0"
    return f"+{mag}" if value > 0.0 else f"-{mag}"


def _coupon_stack_values(state: game.Game, max_items: int = 12) -> list[float]:
    """Returns up to ``max_items`` upcoming face values in the coupon stack."""
    rem = state.remaining_coupons
    if rem <= 0:
        return []
    count = min(rem, max_items)
    values: list[float] = []
    for idx in range(count):
        val = state.top_coupon - idx * state.coupon_step
        values.append(0.0 if val < _COUPON_ZERO_SNAP_EPS else round(val, 6))
    return values


def _format_engine_label(
    engine_cmd: str | None, has_gtp_client: bool, python_playouts: int
) -> str:
    """Formats the UI engine label using only the engine binary basename."""
    if engine_cmd is not None:
        try:
            parts = shlex.split(engine_cmd)
        except ValueError:
            parts = [engine_cmd]
        binary = os.path.basename(parts[0]) if parts else "engine"
        return f"GTP: {binary or 'engine'}"
    if has_gtp_client:
        return "GTP client"
    return f"Python MCTS ({python_playouts} playouts)"


def _is_loopback_host(host: str) -> bool:
    """Returns True when ``host`` is a loopback address or hostname."""
    return host.strip().lower() in _LOOPBACK_HOSTS


def _allowed_host_headers(host: str, port: int) -> frozenset[str] | None:
    """Returns allowed ``Host`` values, or None for wildcard binds."""
    norm = host.strip().lower()
    if norm in _WILDCARD_HOSTS:
        return None
    bases: tuple[str, ...]
    if norm in _LOOPBACK_HOSTS:
        bases = ("127.0.0.1", "localhost", "[::1]")
    elif ":" in norm and not norm.startswith("["):
        bases = (f"[{norm}]",)
    else:
        bases = (norm,)
    allowed: set[str] = {f"{base}:{port}" for base in bases}
    if port == 80:
        allowed.update(bases)
    return frozenset(allowed)


class LiveEnvGoSession:
    """Stateful Environmental Go game controller with live panel snapshots."""

    def __init__(
        self,
        komi: float = 7.5,
        coupon_config: game.CouponConfig | None = None,
        human_color: str = "b",
        engine_cmd: str | None = None,
        gtp_client: probe_temp.GtpProbeClient | None = None,
        python_playouts: int = 60,
        c_score: float = mcts_player.DEFAULT_C_SCORE,
        threads: int | None = None,
    ) -> None:
        if not math.isfinite(komi):
            raise ValueError("komi must be finite.")
        if python_playouts < 1:
            raise ValueError("python_playouts must be >= 1.")
        if not math.isfinite(c_score) or c_score < 0.0:
            raise ValueError("c_score must be finite and non-negative.")
        probe_temp.validate_gtp_threads(threads)
        self._lock = threading.Lock()
        self._engine_cmd = engine_cmd
        self._owns_gtp = gtp_client is None and engine_cmd is not None
        self._gtp: probe_temp.GtpProbeClient | None = None
        self._python_playouts = python_playouts
        self._c_score = c_score
        self.engine_label = _format_engine_label(
            engine_cmd, gtp_client is not None, python_playouts
        )

        # Validate side, komi, and coupon_config before spawning any subprocess.
        self.human_color = self._norm_side(human_color)
        self.komi = komi
        self.initial_coupons = (
            coupon_config
            if coupon_config is not None
            else game.CouponConfig(12.0, 0.5, 24)
        )
        self.state = game.Game(
            board_size=macros.BOARD_SIZE,
            komi=self.komi,
            gui=False,
            coupon_config=self.initial_coupons,
        )
        self.moves: list[tuple[str, str]] = []
        self.history_labels: list[str] = []
        self.black_coupon_sum = 0.0
        self.white_coupon_sum = 0.0
        self.resigned = False
        self.last_eval: EvalSnapshot | None = None

        if gtp_client is not None:
            self._gtp = gtp_client
        elif engine_cmd is not None:
            gtp_cmd: list[str] | str = (
                probe_temp.append_gtp_threads(engine_cmd, threads)
                if threads is not None
                else engine_cmd
            )
            self._gtp = probe_temp.GtpProbeClient(command=gtp_cmd)
        try:
            self._sync_gtp()
        except Exception:
            self.close()
            raise

    @staticmethod
    def _norm_side(color: str) -> str:
        """Normalizes a side string to ``'b'`` or ``'w'``."""
        mapping = {"b": "b", "black": "b", "w": "w", "white": "w"}
        normalized = mapping.get(color.strip().lower())
        if normalized is None:
            raise ValueError(f"Invalid color: {color!r}")
        return normalized

    def close(self) -> None:
        """Closes any managed GTP engine subprocess safely under lock."""
        with self._lock:
            if self._owns_gtp and self._gtp is not None:
                self._gtp.close()
                self._gtp = None

    def _sync_gtp(self) -> None:
        """Synchronizes a connected GTP engine to the current session state."""
        if self._gtp is None:
            return
        self._gtp.send_command("clear_board")
        self._gtp.send_command(f"komi {self.komi:.8g}")
        cfg = self.initial_coupons
        self._gtp.send_command(
            f"set_coupons {cfg.top_coupon:.8g} "
            f"{cfg.coupon_step:.8g} {cfg.num_coupons}"
        )
        for color, move_tok in self.moves:
            self._gtp.send_command(f"play {color} {move_tok}")

    def _apply_local_move(self, color: str, move_tok: str) -> str:
        """Validates and applies one move to the local ``game.Game`` state."""
        if self.state.done:
            raise ValueError("Game is already finished.")
        expected = "b" if self.state.turn == macros.BLACK else "w"
        if color != expected:
            raise ValueError(f"Expected {expected.upper()} to move.")
        action = probe_temp.gtp_move_to_action(color, move_tok)
        if not self.state.is_legal_action(action):
            raise ValueError(f"Illegal move: {move_tok}")

        canonical = probe_temp.action_to_gtp_token(action)
        coupon_val = self.state.top_coupon
        self.state.move(action)
        self.moves.append((color, canonical))

        prefix = "B" if color == "b" else "W"
        if action.type == macros.COUPON:
            if color == "b":
                self.black_coupon_sum += coupon_val
            else:
                self.white_coupon_sum += coupon_val
            sign = "+" if color == "b" else "-"
            self.history_labels.append(
                f"{prefix} COUPON ({sign}{_fmt_num(coupon_val)})"
            )
        else:
            if action.type == macros.RESIGN:
                self.resigned = True
            self.history_labels.append(f"{prefix} {canonical}")
        return canonical

    def _run_engine_eval_and_move(self) -> tuple[str, EvalSnapshot]:
        """Queries the backend engine for best move and evaluation."""
        if self._gtp is not None:
            payload = self._gtp.send_command("eval_state")
            best_move, wr, score_mean = probe_temp.parse_eval_state_response(
                payload
            )
            return best_move, EvalSnapshot(wr, score_mean, best_move)

        side_int = self.state.turn
        searcher = mcts_player.MCTSPlayer(
            macros.BOARD_SIZE,
            side_int,
            mcts_player.simple_mcts_evaluation,
            playouts=self._python_playouts,
            c_score=self._c_score,
            eval_mode=True,
        )
        best_action = searcher.get_move(self.state)
        assert searcher.last_root is not None
        wr = (searcher.last_root.mean_win() + 1.0) / 2.0
        score_mean = searcher.last_root.mean_score()
        best_tok = probe_temp.action_to_gtp_token(best_action)
        return best_tok, EvalSnapshot(wr, score_mean, best_tok)

    def _terminal_eval_locked(self) -> EvalSnapshot:
        """Builds an exact terminal evaluation snapshot for a finished game."""
        wr = 0.5
        if self.state.winner == macros.BLACK:
            wr = 1.0
        elif self.state.winner == macros.WHITE:
            wr = 0.0
        score = (
            (1.0 if self.state.winner == macros.BLACK else -1.0)
            if self.resigned
            else self.state.score()
        )
        return EvalSnapshot(wr, score, "NONE")

    def _restore_locked(
        self,
        kept_moves: list[tuple[str, str]],
        saved_eval: EvalSnapshot | None,
    ) -> None:
        """Restores local state and best-effort resyncs GTP after a failure."""
        self._rebuild_local_locked(kept_moves)
        self.last_eval = saved_eval
        with contextlib.suppress(RuntimeError, OSError):
            self._sync_gtp()

    def play_human_and_reply(self, move_tok: str) -> dict[str, Any]:
        """Applies the human's move and automatically plays the bot's reply."""
        with self._lock:
            if self.state.done:
                raise ValueError("Game is already finished.")
            turn_str = "b" if self.state.turn == macros.BLACK else "w"
            if turn_str != self.human_color:
                raise ValueError(
                    f"It is currently {turn_str.upper()}'s (bot's) turn."
                )
            prev_moves = list(self.moves)
            prev_eval = self.last_eval
            canonical = self._apply_local_move(turn_str, move_tok)
            try:
                if self._gtp is not None:
                    self._gtp.send_command(f"play {turn_str} {canonical}")
                if self.state.done:
                    self.last_eval = self._terminal_eval_locked()
                else:
                    self._play_bot_turn_locked()
            except Exception:
                self._restore_locked(prev_moves, prev_eval)
                raise
            return self._snapshot_locked()

    def _play_bot_turn_locked(self) -> None:
        """Executes one bot move while holding ``self._lock``."""
        if self.state.done:
            return
        bot_color = "b" if self.state.turn == macros.BLACK else "w"
        best_move, eval_snap = self._run_engine_eval_and_move()
        if best_move == "NONE":
            raise RuntimeError("Engine returned NONE on a non-terminal state.")
        canonical = self._apply_local_move(bot_color, best_move)
        if self._gtp is not None:
            self._gtp.send_command(f"play {bot_color} {canonical}")
        self.last_eval = eval_snap

    def play_bot_move(self) -> dict[str, Any]:
        """Runs one bot move on the current turn (e.g., when human is White)."""
        with self._lock:
            self._play_bot_turn_locked()
            return self._snapshot_locked()

    def evaluate_current(self) -> dict[str, Any]:
        """Runs a non-mutating engine evaluation at the current position."""
        with self._lock:
            if self.state.done:
                self.last_eval = self._terminal_eval_locked()
            else:
                _, eval_snap = self._run_engine_eval_and_move()
                self.last_eval = eval_snap
            return self._snapshot_locked()

    def probe_current_temperature(
        self, t_min: float = 0.0, t_max: float = 12.0, step: float = 0.5
    ) -> dict[str, float]:
        """Estimates Black/White temperatures at the current board position.

        Raises:
            ValueError: If the game is finished or non-board moves (such as
                prior coupons or passes) are in the move history.
        """
        with self._lock:
            if self.state.done:
                raise ValueError("Cannot probe temperature on a finished game.")
            for _, tok in self.moves:
                if tok in {"COUPON", "PASS", "RESIGN"}:
                    raise ValueError(
                        "Temperature probing requires a board-only move "
                        "history (no prior COUPON/PASS moves)."
                    )
            if self._gtp is not None:
                evaluator = self._gtp.evaluate
            else:
                evaluator = probe_temp.PythonMctsProbeClient(
                    mcts_player.simple_mcts_evaluation,
                    playouts=self._python_playouts,
                    score_only=True,
                ).evaluate
            failed = False
            try:
                b_temp = probe_temp.binary_search_temperature(
                    evaluator,
                    self.moves,
                    komi=self.komi,
                    side_to_move="b",
                    t_min=t_min,
                    t_max=t_max,
                    step=step,
                )
                w_temp = probe_temp.binary_search_temperature(
                    evaluator,
                    self.moves,
                    komi=self.komi,
                    side_to_move="w",
                    t_min=t_min,
                    t_max=t_max,
                    step=step,
                )
            except Exception:
                failed = True
                raise
            finally:
                if failed:
                    with contextlib.suppress(RuntimeError, OSError):
                        self._sync_gtp()
                else:
                    self._sync_gtp()
            return {
                "black_temperature": b_temp,
                "white_temperature": w_temp,
                "estimated_temperature": min(b_temp, w_temp),
            }

    def undo(self) -> dict[str, Any]:
        """Rewinds back to the human player's previous turn."""
        with self._lock:
            last_human_idx = -1
            for idx in range(len(self.moves) - 1, -1, -1):
                if self.moves[idx][0] == self.human_color:
                    last_human_idx = idx
                    break
            if last_human_idx < 0:
                return self._snapshot_locked()
            prev_moves = list(self.moves)
            prev_eval = self.last_eval
            try:
                self._rebuild_locked(self.moves[:last_human_idx])
            except Exception:
                self._restore_locked(prev_moves, prev_eval)
                raise
            return self._snapshot_locked()

    def new_game(
        self,
        human_color: str,
        komi: float,
        coupon_config: game.CouponConfig,
    ) -> dict[str, Any]:
        """Atomically starts a fresh game with updated komi, coupons & color."""
        with self._lock:
            if not math.isfinite(komi):
                raise ValueError("komi must be finite.")
            norm_color = self._norm_side(human_color)
            # Validate komi and CouponConfig before mutating session state.
            candidate = game.Game(
                board_size=macros.BOARD_SIZE,
                komi=komi,
                gui=False,
                coupon_config=coupon_config,
            )
            prev = (
                self.human_color,
                self.komi,
                self.initial_coupons,
                list(self.moves),
                self.last_eval,
            )
            self.human_color = norm_color
            self.komi = komi
            self.initial_coupons = coupon_config
            self.state = candidate
            self.moves = []
            self.history_labels = []
            self.black_coupon_sum = 0.0
            self.white_coupon_sum = 0.0
            self.resigned = False
            self.last_eval = None
            try:
                self._sync_gtp()
                if self.human_color == "w":
                    self._play_bot_turn_locked()
            except Exception:
                self.human_color, self.komi, self.initial_coupons = prev[:3]
                self._restore_locked(prev[3], prev[4])
                raise
            return self._snapshot_locked()

    def _rebuild_local_locked(self, kept_moves: list[tuple[str, str]]) -> None:
        """Reconstructs local ``game.Game`` state from ``kept_moves``."""
        self.state = game.Game(
            board_size=macros.BOARD_SIZE,
            komi=self.komi,
            gui=False,
            coupon_config=self.initial_coupons,
        )
        self.moves = []
        self.history_labels = []
        self.black_coupon_sum = 0.0
        self.white_coupon_sum = 0.0
        self.resigned = False
        self.last_eval = None
        for color, tok in kept_moves:
            self._apply_local_move(color, tok)

    def _rebuild_locked(self, kept_moves: list[tuple[str, str]]) -> None:
        """Reconstructs local game state and resyncs GTP from ``kept_moves``."""
        self._rebuild_local_locked(kept_moves)
        self._sync_gtp()

    def _format_result(self) -> str:
        """Formats final result text for finished games."""
        if self.resigned:
            return "B+R" if self.state.winner == macros.BLACK else "W+R"
        score = self.state.score()
        if abs(score) <= 1e-4:
            return "0 (Draw)"
        if score > 0.0:
            return f"B+{_fmt_num(score)}"
        return f"W+{_fmt_num(-score)}"

    def snapshot(self) -> dict[str, Any]:
        """Returns a thread-safe JSON-serializable snapshot of board & panel."""
        with self._lock:
            return self._snapshot_locked()

    def _snapshot_locked(self) -> dict[str, Any]:
        """Builds a snapshot dictionary while holding ``self._lock``."""
        last_xy: list[int] | None = None
        if self.moves:
            last_act = probe_temp.gtp_move_to_action(*self.moves[-1])
            if (
                last_act.type == macros.PLAY
                and last_act.x is not None
                and last_act.y is not None
            ):
                last_xy = [last_act.x, last_act.y]

        ko_row, ko_col = self.state.ko_point
        ko_pt = [ko_row, ko_col] if ko_row >= 0 and ko_col >= 0 else None
        pass_legal = not self.state.done and self.state.is_legal_action(
            game.Action(self.state.turn, macros.PASS)
        )
        can_undo = any(color == self.human_color for color, _ in self.moves)
        return {
            "engine_label": self.engine_label,
            "human_color": self.human_color,
            "turn": "b" if self.state.turn == macros.BLACK else "w",
            "done": self.state.done,
            "can_undo": can_undo,
            "result_text": self._format_result() if self.state.done else "",
            "komi": self.state.komi,
            "current_score": self.state.score(),
            "board": [list(row) for row in self.state.board],
            "last_move": self.history_labels[-1] if self.history_labels else "",
            "last_move_xy": last_xy,
            "ko_point": ko_pt,
            "pass_legal": pass_legal,
            "initial_top_coupon": self.initial_coupons.top_coupon,
            "initial_coupon_step": self.initial_coupons.coupon_step,
            "initial_num_coupons": self.initial_coupons.num_coupons,
            "top_coupon": self.state.top_coupon,
            "coupon_step": self.state.coupon_step,
            "remaining_coupons": self.state.remaining_coupons,
            "coupon_stack_preview": _coupon_stack_values(self.state),
            "coupon_score_diff": self.state.coupon_score_diff,
            "black_coupon_sum": self.black_coupon_sum,
            "white_coupon_sum": self.white_coupon_sum,
            "history": list(self.history_labels),
            "last_eval": (
                dataclasses.asdict(self.last_eval)
                if self.last_eval is not None
                else None
            ),
        }


def _format_eval_bar(winrate: float, width: int = 16) -> str:
    """Renders an ASCII Black/White winrate gauge."""
    filled = max(0, min(width, round(winrate * width)))
    return "[" + ("#" * filled) + ("-" * (width - filled)) + "]"


def _build_panel_lines(snap: dict[str, Any]) -> list[str]:
    """Builds the 9 right-hand live Coupon Stack & Eval panel lines."""
    turn_str = (
        f"GAME OVER ({snap['result_text']})"
        if snap["done"]
        else ("Black (X)" if snap["turn"] == "b" else "White (O)")
    )
    rem = snap["remaining_coupons"]
    preview = snap["coupon_stack_preview"]
    if rem > 0 and preview:
        top_card = f"[ TOP: +{_fmt_num(preview[0])} pts ]  ({rem} left)"
        next_vals = " ".join(_fmt_num(v) for v in preview[1:7])
        if rem > 7:
            next_vals = f"{next_vals} ..." if next_vals else "..."
        stack_line = f"Next:      {next_vals or '(last coupon)'}"
    else:
        top_card = "[ EMPTY STACK ]  (0 left)"
        stack_line = (
            "Next:      (game over)"
            if snap["done"]
            else "Next:      (PASS is now legal)"
        )

    diff = snap["coupon_score_diff"]
    if abs(diff) < 1e-6:
        diff_str = "0 (even)"
    elif diff > 0:
        diff_str = f"B +{_fmt_num(diff)}"
    else:
        diff_str = f"W +{_fmt_num(-diff)}"

    eval_info = snap["last_eval"]
    if eval_info is not None:
        wr = eval_info["winrate"]
        sc = eval_info["score_mean"]
        eval_line = (
            f"Eval:      B {wr * 100:.1f}% {_fmt_signed(sc)} "
            f"(best {eval_info['best_move']})"
        )
        bar_line = f"Gauge:     {_format_eval_bar(wr)}"
    else:
        eval_line = "Eval:      (type 'eval' or play a move)"
        bar_line = f"Gauge:     {_format_eval_bar(0.5)}"

    return [
        f"Turn:      {turn_str}",
        f"Komi:      {_fmt_num(snap['komi'])}  |  "
        f"Step: {_fmt_num(snap['coupon_step'])}",
        f"Coupon:    {top_card}",
        stack_line,
        f"Diff:      {diff_str}  "
        f"(B {_fmt_num(snap['black_coupon_sum'])} / "
        f"W {_fmt_num(snap['white_coupon_sum'])})",
        f"Last move: {snap['last_move'] or 'none'}",
        eval_line,
        bar_line,
        "Commands:  <coord> | coupon | pass | eval | temp | undo | quit",
    ]


def _format_board_row(
    row: int,
    board_row: list[int],
    last_row: int,
    last_col: int,
    panel_line: str,
) -> str:
    """Formats one ASCII Goban row paired with its right-hand panel text."""
    gtp_row = macros.BOARD_SIZE - row
    chars = [f" {gtp_row} "]
    for col, stone in enumerate(board_row):
        if row == last_row and col == last_col:
            chars.append("(")
        elif row == last_row and col == last_col + 1:
            chars.append(")")
        else:
            chars.append(" ")
        if stone == macros.BLACK:
            chars.append("X")
        elif stone == macros.WHITE:
            chars.append("O")
        elif (row, col) in _STAR_POINTS:
            chars.append("+")
        else:
            chars.append(".")
    end_sep = (
        ")" if row == last_row and last_col == macros.BOARD_SIZE - 1 else " "
    )
    chars.append(f"{end_sep} {gtp_row} | {panel_line}")
    return "".join(chars)


def render_board_and_panel(snap: dict[str, Any]) -> str:
    """Renders a 9x9 ASCII Goban side-by-side with a live Coupon Stack Panel.

    Args:
        snap: Snapshot dictionary returned by ``LiveEnvGoSession.snapshot()``.

    Returns:
        Multi-line string suitable for live terminal display.
    """
    last_xy = snap["last_move_xy"]
    last_row, last_col = (last_xy[0], last_xy[1]) if last_xy else (-1, -1)
    panel = _build_panel_lines(snap)
    board = snap["board"]
    lines = ["    A B C D E F G H J    | Environmental Go — Live Coupon Panel"]
    for row in range(macros.BOARD_SIZE):
        lines.append(
            _format_board_row(row, board[row], last_row, last_col, panel[row])
        )
    lines.append("    A B C D E F G H J")
    return "\n".join(lines)


def _parse_float_field(body: dict[str, Any], key: str, default: float) -> float:
    """Extracts a finite float field from a JSON payload."""
    val = body.get(key, default)
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Field {key!r} must be a finite number.")
    parsed = float(val)
    if not math.isfinite(parsed):
        raise ValueError(f"Field {key!r} must be finite.")
    return parsed


def _parse_int_field(body: dict[str, Any], key: str, default: int) -> int:
    """Extracts an exact integer field from a JSON payload."""
    val = body.get(key, default)
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Field {key!r} must be an integer.")
    if isinstance(val, float) and not val.is_integer():
        raise ValueError(f"Field {key!r} must be an integer.")
    return int(val)


def _handle_terminal_command(
    session: LiveEnvGoSession, raw: str
) -> tuple[bool, str]:
    """Executes one interactive terminal command, returning ``(quit, msg)``."""
    cmd = raw.lower()
    if cmd in {"q", "quit", "exit"}:
        return True, ""

    msg = ""
    try:
        if cmd in {"u", "undo"}:
            session.undo()
            msg = "Undid last turn."
        elif cmd in {"e", "eval"}:
            session.evaluate_current()
            msg = "Updated engine evaluation."
        elif cmd in {"t", "temp"}:
            res = session.probe_current_temperature()
            msg = (
                f"Estimated T* = {res['estimated_temperature']:.2f} "
                f"(Black={res['black_temperature']:.2f}, "
                f"White={res['white_temperature']:.2f})"
            )
        elif cmd == "new":
            session.new_game(
                session.human_color, session.komi, session.initial_coupons
            )
            msg = "Started new game."
        else:
            move_tok = (
                "COUPON" if cmd == "c" else ("PASS" if cmd == "p" else raw)
            )
            session.play_human_and_reply(move_tok)
    except (ValueError, RuntimeError) as exc:
        prefix = "Temp probe error" if cmd in {"t", "temp"} else "Error"
        msg = f"{prefix}: {exc}"
    return False, msg


def run_terminal_ui(
    session: LiveEnvGoSession, clear_screen: bool = True
) -> None:
    """Runs the live terminal interactive board + coupon stack panel."""
    if session.human_color == "w" and not session.moves:
        session.play_bot_move()

    message = ""
    while True:
        snap = session.snapshot()
        if clear_screen and sys.stdout.isatty():
            sys.stdout.write("\033[2J\033[H")
        print(render_board_and_panel(snap))
        if message:
            print(f"\n> {message}")
            message = ""

        try:
            raw = input("\nYour move> ").strip()
        except EOFError:
            print("\nExiting.")
            break
        if not raw:
            continue

        should_exit, message = _handle_terminal_command(session, raw)
        if should_exit:
            break


def _dispatch_post_action(
    session: LiveEnvGoSession, path: str, body: dict[str, Any]
) -> tuple[int, dict[str, Any]]:
    """Dispatches one validated POST API request to ``session``."""
    if path == "/api/move":
        move_tok = str(body.get("move", "")).strip()
        if not move_tok:
            raise ValueError("Missing 'move' field.")
        return 200, session.play_human_and_reply(move_tok)
    if path == "/api/eval":
        return 200, session.evaluate_current()
    if path == "/api/probe_temp":
        return 200, session.probe_current_temperature()
    if path == "/api/undo":
        return 200, session.undo()
    if path == "/api/new_game":
        cfg = game.CouponConfig(
            top_coupon=_parse_float_field(body, "top_coupon", 12.0),
            coupon_step=_parse_float_field(body, "coupon_step", 0.5),
            num_coupons=_parse_int_field(body, "num_coupons", 24),
        )
        snap = session.new_game(
            human_color=str(body.get("human_color", "b")),
            komi=_parse_float_field(body, "komi", 7.5),
            coupon_config=cfg,
        )
        return 200, snap
    return 404, {"error": "Not found"}


class _IPv6ThreadingHTTPServer(http.server.ThreadingHTTPServer):
    """ThreadingHTTPServer bound to IPv6 sockets."""

    address_family = socket.AF_INET6


def create_web_server(
    session: LiveEnvGoSession,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> http.server.ThreadingHTTPServer:
    """Creates a local HTTP server serving the live web Goban + coupon panel."""
    if not _is_loopback_host(host):
        print(
            f"Warning: binding web server to non-loopback host {host!r} "
            "exposes unauthenticated game controls.",
            file=sys.stderr,
            flush=True,
        )
    html_bytes = _HTML_PATH.read_bytes()
    compute_lock = threading.Lock()
    bound_port: list[int] = [port]

    class _Handler(http.server.BaseHTTPRequestHandler):
        """Serves the live Goban HTML page and JSON move/panel endpoints."""

        timeout = _REQUEST_TIMEOUT_SEC

        # pylint: disable-next=arguments-differ
        def log_message(self, *args: Any) -> None:
            """Suppresses default per-request stderr access logs."""
            del args

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            """Serializes and writes a JSON HTTP response."""
            encoded = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def _check_host_and_origin(self, check_origin: bool) -> bool:
            """Validates ``Host`` and optional ``Origin`` headers."""
            allowed = _allowed_host_headers(host, bound_port[0])
            raw_host = (self.headers.get("Host") or "").strip().lower()
            if allowed is not None and raw_host not in allowed:
                self._send_json(403, {"error": "Forbidden Host header."})
                return False
            origin = self.headers.get("Origin") if check_origin else None
            if origin is not None:
                parsed = urllib.parse.urlsplit(origin)
                origin_host = parsed.netloc.lower()
                valid_scheme = parsed.scheme in {"http", "https"}
                valid_host = (
                    origin_host in allowed
                    if allowed is not None
                    else origin_host == raw_host
                )
                if (
                    not valid_scheme
                    or not valid_host
                    or parsed.path not in {"", "/"}
                    or parsed.query
                    or parsed.fragment
                ):
                    self._send_json(403, {"error": "Forbidden Origin header."})
                    return False
            return True

        def _read_json(self) -> dict[str, Any]:
            """Reads and validates a bounded JSON request object."""
            raw_len = self.headers.get("Content-Length", "0")
            length = int(raw_len)
            if length < 0 or length > _MAX_BODY_BYTES:
                raise ValueError("Invalid request Content-Length.")
            if length == 0:
                return {}
            raw_body = self.rfile.read(length)
            parsed = json.loads(raw_body.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON body must be an object.")
            return parsed

        def do_GET(self) -> None:  # pylint: disable=invalid-name
            """Handles GET requests for the HTML page and current game state."""
            if not self._check_host_and_origin(check_origin=False):
                return
            if self.path in {"/", "/index.html"}:
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return
            if self.path == "/api/state":
                self._send_json(200, session.snapshot())
                return
            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:  # pylint: disable=invalid-name
            """Handles POST actions (move, eval, probe_temp, undo, new_game)."""
            if not self._check_host_and_origin(check_origin=True):
                return
            raw_ct = self.headers.get("Content-Type", "")
            media_type = raw_ct.split(";", 1)[0].strip().lower()
            if media_type != "application/json":
                self._send_json(
                    415, {"error": "Content-Type must be application/json."}
                )
                return
            try:
                body = self._read_json()
            except (
                OverflowError,
                TypeError,
                ValueError,
                UnicodeDecodeError,
                json.JSONDecodeError,
            ) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            if not compute_lock.acquire(blocking=False):
                self._send_json(
                    429, {"error": "Server is busy handling another request."}
                )
                return
            try:
                code, payload = _dispatch_post_action(session, self.path, body)
                self._send_json(code, payload)
            except (
                OverflowError,
                TypeError,
                ValueError,
                RuntimeError,
            ) as exc:
                self._send_json(400, {"error": str(exc)})
            finally:
                compute_lock.release()

    bind_host = (
        host[1:-1] if host.startswith("[") and host.endswith("]") else host
    )
    server_cls: type[http.server.ThreadingHTTPServer] = (
        _IPv6ThreadingHTTPServer
        if ":" in bind_host
        else http.server.ThreadingHTTPServer
    )
    server = server_cls((bind_host, port), _Handler)
    bound_port[0] = int(server.server_address[1])
    return server


def build_arg_parser() -> argparse.ArgumentParser:
    """Builds the CLI argument parser for ``play_envgo.py``."""
    parser = argparse.ArgumentParser(
        description=(
            "Play Environmental Go live against Roost (terminal or web)."
        )
    )
    parser.add_argument(
        "--engine-cmd",
        default=None,
        help=(
            "GTP engine command (e.g. "
            "'./cpp/build-release/roost gtp m.pt 400')."
        ),
    )
    parser.add_argument(
        "--playouts",
        type=int,
        default=60,
        help=(
            "Playouts for built-in Python MCTS fallback (when no --engine-cmd)."
        ),
    )
    parser.add_argument(
        "--human-color",
        choices=["b", "w"],
        default="b",
        help="Side played by the human ('b' or 'w').",
    )
    parser.add_argument("--komi", type=float, default=7.5)
    parser.add_argument("--top-coupon", type=float, default=12.0)
    parser.add_argument("--coupon-step", type=float, default=0.5)
    parser.add_argument("--num-coupons", type=int, default=24)
    parser.add_argument(
        "--web",
        action="store_true",
        help="Launch interactive browser Goban + live coupon stack panel.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Optional search threads forwarded to roost gtp (1..64).",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for interactive Environmental Go play."""
    args = build_arg_parser().parse_args(argv)
    try:
        probe_temp.validate_gtp_threads(args.threads)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    cfg = game.CouponConfig(
        top_coupon=args.top_coupon,
        coupon_step=args.coupon_step,
        num_coupons=args.num_coupons,
    )
    session = LiveEnvGoSession(
        komi=args.komi,
        coupon_config=cfg,
        human_color=args.human_color,
        engine_cmd=args.engine_cmd,
        python_playouts=args.playouts,
        threads=args.threads,
    )
    try:
        if args.web:
            if session.human_color == "w":
                session.play_bot_move()
            server = create_web_server(session, host=args.host, port=args.port)
            actual_port = server.server_address[1]
            print(
                f"Live Environmental Go board running at "
                f"http://{args.host}:{actual_port}/  (Ctrl+C to stop)"
            )
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                print("\nShutting down.")
            finally:
                server.server_close()
        else:
            run_terminal_ui(session)
    finally:
        session.close()


if __name__ == "__main__":
    main()
