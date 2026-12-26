"""Python reference Environmental Go game engine mirroring C++ GameState."""

import copy
import dataclasses
import math
import random
import struct
import time
from typing import Any

import display
import macros

_NEIGHBORS: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _to_f32(value: float) -> float:
    """Rounds a Python float to IEEE-754 float32 for exact C++ parity."""
    return float(struct.unpack("f", struct.pack("f", value))[0])


_ZERO_SNAP_EPS: float = _to_f32(1e-4)
SCORE_WIN_EPS: float = _to_f32(1e-4)


@dataclasses.dataclass(frozen=True)
class CouponConfig:
    """Parameterized arithmetic coupon stack configuration.

    Attributes:
        top_coupon: Face value of the top coupon (must be >= 0).
        coupon_step: Decrement applied after each coupon is taken (>= 0).
        num_coupons: Initial coupon count in ``[0, macros.MAX_COUPONS]``.
    """

    top_coupon: float = 0.0
    coupon_step: float = 0.5
    num_coupons: int = 0


class Action:
    """Represents a player action (play, pass, coupon, or resign)."""

    def __init__(
        self,
        color: int,
        action_type: int,
        x: int | None = None,
        y: int | None = None,
    ) -> None:
        self.color = color
        self.type = action_type
        self.x = x
        self.y = y

    def get_info(self) -> tuple[int, int, int | None, int | None]:
        """Returns the action fields as a tuple."""
        return self.color, self.type, self.x, self.y

    def to_index(self, board_size: int = macros.BOARD_SIZE) -> int:
        """Converts this action into its canonical integer action index.

        Args:
            board_size: Side length of the square Go board.

        Returns:
            Action index (0..board_size^2-1 play, board_size^2 pass,
            board_size^2+1 coupon, board_size^2+2 resign).

        Raises:
            ValueError: If action type is unknown or play coords are missing.
        """
        num_points = board_size * board_size
        if self.type == macros.PASS:
            return num_points
        if self.type == macros.COUPON:
            return num_points + 1
        if self.type == macros.RESIGN:
            return num_points + 2
        if (
            self.type == macros.PLAY
            and self.x is not None
            and self.y is not None
        ):
            return self.x * board_size + self.y
        raise ValueError(f"Invalid action for indexing: {self}")

    @classmethod
    def from_index(
        cls,
        color: int,
        index: int,
        board_size: int = macros.BOARD_SIZE,
    ) -> "Action":
        """Constructs an Action from a canonical integer action index.

        Args:
            color: Player color (macros.BLACK or macros.WHITE).
            index: Action index in ``[0, board_size^2 + 2]``.
            board_size: Side length of the square Go board.

        Returns:
            Corresponding Action instance.

        Raises:
            ValueError: If ``index`` is out of bounds.
        """
        num_points = board_size * board_size
        if 0 <= index < num_points:
            return cls(
                color, macros.PLAY, index // board_size, index % board_size
            )
        if index == num_points:
            return cls(color, macros.PASS)
        if index == num_points + 1:
            return cls(color, macros.COUPON)
        if index == num_points + 2:
            return cls(color, macros.RESIGN)
        raise ValueError(f"Action index out of range: {index}")

    def __str__(self) -> str:
        if self.type == macros.PASS:
            return "PASS"
        if self.type == macros.COUPON:
            return "COUPON"
        if self.type == macros.RESIGN:
            return "RESIGN"
        return f"PLAY ({self.x}, {self.y})"


def _clone_action(action: Action | None) -> Action | None:
    """Returns a copy of an Action, or None."""
    if action is None:
        return None
    return Action(action.color, action.type, action.x, action.y)


class GameState:
    """Immutable-style snapshot of board, turn, and most recent action."""

    def __init__(
        self,
        board: list[list[int]],
        turn: int,
        most_recent_action: Action | None,
    ) -> None:
        self.board = board
        self.turn = turn
        self.most_recent_action = most_recent_action

    def __str__(self) -> str:
        return f"{self.board}{self.turn}"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GameState):
            return NotImplemented
        return self.board == other.board and self.turn == other.turn

    __hash__ = None  # type: ignore[assignment]


class Game:
    """Mutable Environmental Go board state and rules engine."""

    def __init__(
        self,
        board_size: int = macros.BOARD_SIZE,
        handi: int = 0,
        komi: float = 0.0,
        gui: bool = False,
        coupon_config: CouponConfig | None = None,
    ) -> None:
        config = CouponConfig() if coupon_config is None else coupon_config
        if not (
            math.isfinite(komi)
            and math.isfinite(config.top_coupon)
            and math.isfinite(config.coupon_step)
        ):
            raise ValueError("komi and coupon values must be finite.")
        if not 0 <= config.num_coupons <= macros.MAX_COUPONS:
            raise ValueError(
                f"num_coupons out of range [0, {macros.MAX_COUPONS}]: "
                f"{config.num_coupons}"
            )
        if config.top_coupon < 0.0 or config.coupon_step < 0.0:
            raise ValueError("coupon values must be non-negative.")

        self.board_size = board_size
        self.komi = _to_f32(komi)
        self.handi = handi
        self.top_coupon = 0.0
        self.coupon_step = 0.0
        self.remaining_coupons = 0
        self.coupon_score_diff = 0.0
        if config.num_coupons > 0:
            top_f32 = _to_f32(config.top_coupon)
            self.top_coupon = 0.0 if top_f32 < _ZERO_SNAP_EPS else top_f32
            self.coupon_step = _to_f32(config.coupon_step)
            self.remaining_coupons = config.num_coupons

        self.board: list[list[int]] = [
            [macros.EMPTY for _ in range(board_size)] for _ in range(board_size)
        ]
        self.prev_board: list[list[int]] = [
            [macros.EMPTY for _ in range(board_size)] for _ in range(board_size)
        ]
        self.done = False
        self.winner = macros.EMPTY
        self.turn = macros.BLACK
        self.turns = 0
        self.passes = 0
        self.ko_point: tuple[int, int] = (-1, -1)
        self.most_recent_action: Action | None = None
        self.prev_game_state = GameState(
            copy.deepcopy(self.prev_board), self.turn, None
        )
        self.gui = gui
        self.viewer: display.GameViewer | None = None
        if self.gui:
            self.viewer = display.GameViewer(self.board_size)
            self.viewer.start()
        self._liberties = 0
        self._chain: set[tuple[int, int]] = set()
        self._visited: set[tuple[int, int]] = set()
        self._white_reachable: list[list[bool]] = [
            [False for _ in range(board_size)] for _ in range(board_size)
        ]
        self._black_reachable: list[list[bool]] = [
            [False for _ in range(board_size)] for _ in range(board_size)
        ]

    @classmethod
    def from_other(cls, other: "Game") -> "Game":
        """Creates a headless deep copy of another Game instance.

        Args:
            other: Source game to clone.

        Returns:
            Independent copy of ``other`` with GUI disabled.
        """
        size = other.board_size
        clone = cls.__new__(cls)
        clone.board_size = size
        clone.komi = other.komi
        clone.handi = other.handi
        clone.top_coupon = other.top_coupon
        clone.coupon_step = other.coupon_step
        clone.remaining_coupons = other.remaining_coupons
        clone.coupon_score_diff = other.coupon_score_diff
        clone.board = [row[:] for row in other.board]
        clone.prev_board = [row[:] for row in other.prev_board]
        clone.done = other.done
        clone.winner = other.winner
        clone.turn = other.turn
        clone.turns = other.turns
        clone.passes = other.passes
        clone.ko_point = other.ko_point
        clone.most_recent_action = _clone_action(other.most_recent_action)
        prev_state = other.prev_game_state
        clone.prev_game_state = GameState(
            [row[:] for row in prev_state.board],
            prev_state.turn,
            _clone_action(prev_state.most_recent_action),
        )
        clone.gui = False
        clone.viewer = None
        clone._liberties = 0
        clone._chain = set()
        clone._visited = set()
        clone._white_reachable = [[False] * size for _ in range(size)]
        clone._black_reachable = [[False] * size for _ in range(size)]
        return clone

    def _dfs_score(self, x1: int, y1: int, color: int) -> None:
        """Flood-fills points reachable by ``color`` for Tromp-Taylor score."""
        if color == macros.WHITE:
            if self._white_reachable[x1][y1]:
                return
            self._white_reachable[x1][y1] = True
            for dx, dy in _NEIGHBORS:
                nx, ny = x1 + dx, y1 + dy
                if (
                    0 <= nx < self.board_size
                    and 0 <= ny < self.board_size
                    and self.board[nx][ny] != macros.BLACK
                ):
                    self._dfs_score(nx, ny, macros.WHITE)
            return

        if color != macros.BLACK:
            raise ValueError(f"Expected BLACK or WHITE color, got {color}")
        if self._black_reachable[x1][y1]:
            return
        self._black_reachable[x1][y1] = True
        for dx, dy in _NEIGHBORS:
            nx, ny = x1 + dx, y1 + dy
            if (
                0 <= nx < self.board_size
                and 0 <= ny < self.board_size
                and self.board[nx][ny] != macros.WHITE
            ):
                self._dfs_score(nx, ny, macros.BLACK)

    def _dfs(self, x1: int, y1: int, color: int) -> None:
        """Collects connected stones and counts unique liberties."""
        if (x1, y1) in self._visited:
            return
        self._visited.add((x1, y1))
        if self.board[x1][y1] == macros.EMPTY:
            self._liberties += 1
            return
        if self.board[x1][y1] != color:
            return
        self._chain.add((x1, y1))
        for dx, dy in _NEIGHBORS:
            nx, ny = x1 + dx, y1 + dy
            if 0 <= nx < self.board_size and 0 <= ny < self.board_size:
                self._dfs(nx, ny, color)

    def _start_dfs(self, x1: int, y1: int, color: int) -> None:
        """Resets DFS scratch fields and traverses from (x1, y1)."""
        self._liberties = 0
        self._visited = set()
        self._chain = set()
        self._dfs(x1, y1, color)

    def _remove_neighbor_dead(
        self, x1: int, y1: int, color: int
    ) -> tuple[int, tuple[int, int]]:
        """Removes captured opposing chains adjacent to (x1, y1).

        Returns:
            Tuple ``(captured_count, last_captured_xy)`` summing all captured
            chains, or ``(0, (-1, -1))`` if no stones are captured.
        """
        captured_count = 0
        last_captured_xy = (-1, -1)
        for dx, dy in _NEIGHBORS:
            nx, ny = x1 + dx, y1 + dy
            if (
                0 <= nx < self.board_size
                and 0 <= ny < self.board_size
                and self.board[nx][ny] == -color
            ):
                self._start_dfs(nx, ny, -color)
                if self._liberties == 0:
                    captured_count += len(self._chain)
                    last_captured_xy = (nx, ny)
                    for stone_x, stone_y in self._chain:
                        self.board[stone_x][stone_y] = macros.EMPTY
        return captured_count, last_captured_xy

    def _is_legal_move(
        self,
        x1: int,
        y1: int,
        color: int | None = None,
    ) -> bool:
        """Checks whether playing a stone at (x1, y1) is legal."""
        if color is None:
            color = self.turn
        if not (0 <= x1 < self.board_size and 0 <= y1 < self.board_size):
            return False
        if self.board[x1][y1] != macros.EMPTY:
            return False
        if color == self.turn and (x1, y1) == self.ko_point:
            return False
        for dx, dy in _NEIGHBORS:
            nx, ny = x1 + dx, y1 + dy
            if (
                0 <= nx < self.board_size
                and 0 <= ny < self.board_size
                and self.board[nx][ny] == macros.EMPTY
            ):
                return True
        original_board = [row[:] for row in self.board]
        self.board[x1][y1] = color
        captured_count, _ = self._remove_neighbor_dead(x1, y1, color)
        self._start_dfs(x1, y1, color)
        if self._liberties == 0:
            self.board = original_board
            return False
        repeats_prev = captured_count > 0 and self.board == self.prev_board
        self.board = original_board
        return not repeats_prev

    def _check_ko_point(self, candidate: tuple[int, int]) -> tuple[int, int]:
        """Returns ``candidate`` on simple ko, or ``(-1, -1)`` otherwise."""
        kx, ky = candidate
        if self.done or self.board[kx][ky] != macros.EMPTY:
            return (-1, -1)
        original_board = [row[:] for row in self.board]
        self.board[kx][ky] = self.turn
        captured_count, _ = self._remove_neighbor_dead(kx, ky, self.turn)
        is_ko = captured_count > 0 and self.board == self.prev_board
        self.board = original_board
        return (kx, ky) if is_ko else (-1, -1)

    def _set_winner_from_score(self) -> None:
        """Sets ``self.winner`` from the current exact score."""
        final_score = self.score()
        if final_score > SCORE_WIN_EPS:
            self.winner = macros.BLACK
        elif final_score < -SCORE_WIN_EPS:
            self.winner = macros.WHITE
        else:
            self.winner = macros.EMPTY

    def _pass_is_legal(self) -> bool:
        """Returns True iff PASS is legal under Environmental Go rules."""
        return not (self.remaining_coupons > 0 and self.top_coupon > 0.0)

    def _compute_reachability(self) -> None:
        """Computes Black and White Tromp-Taylor reachability masks."""
        self._white_reachable = [
            [False for _ in range(self.board_size)]
            for _ in range(self.board_size)
        ]
        self._black_reachable = [
            [False for _ in range(self.board_size)]
            for _ in range(self.board_size)
        ]
        for x in range(self.board_size):
            for y in range(self.board_size):
                if self.board[x][y] == macros.WHITE:
                    self._dfs_score(x, y, macros.WHITE)
                elif self.board[x][y] == macros.BLACK:
                    self._dfs_score(x, y, macros.BLACK)

    def ownership_grid(self) -> list[list[int]]:
        """Returns Tromp-Taylor point ownership as a nested integer grid.

        Returns:
            ``board_size x board_size`` list with ``+1`` for Black stones or
            territory, ``-1`` for White stones or territory, and ``0`` for
            dame, seki, or an empty board.
        """
        self._compute_reachability()
        grid: list[list[int]] = []
        for x in range(self.board_size):
            row: list[int] = []
            for y in range(self.board_size):
                black = self._black_reachable[x][y]
                white = self._white_reachable[x][y]
                if black and not white:
                    row.append(1)
                elif white and not black:
                    row.append(-1)
                else:
                    row.append(0)
            grid.append(row)
        return grid

    def ownership(self) -> Any:
        """Returns Tromp-Taylor per-point ownership as an ``int8`` array.

        Returns:
            NumPy ``int8`` array of shape ``(board_size, board_size)`` with
            ``+1`` for Black, ``-1`` for White, and ``0`` for dame or empty
            boards.
        """
        import numpy as np  # noqa: PLC0415

        return np.array(self.ownership_grid(), dtype=np.int8)

    def score(self) -> float:
        """Scores the position using Tromp-Taylor area plus coupon points.

        Returns:
            Signed score from Black's perspective:
            ``area_diff + coupon_score_diff - komi``.
        """
        grid = self.ownership_grid()
        area_diff = sum(cell for row in grid for cell in row)
        return _to_f32(
            _to_f32(float(area_diff) + self.coupon_score_diff) - self.komi
        )

    def is_legal_action(self, action: Action) -> bool:
        """Returns True if ``action`` is legal in the current state."""
        color, action_type, x, y = action.get_info()
        if self.done or color != self.turn:
            return False
        if action_type == macros.RESIGN:
            return True
        if action_type == macros.PASS:
            return self._pass_is_legal()
        if action_type == macros.COUPON:
            return self.remaining_coupons > 0
        return (
            action_type == macros.PLAY
            and x is not None
            and y is not None
            and self._is_legal_move(x, y, color)
        )

    def action_idxs(self) -> list[int]:
        """Returns sorted legal policy indices (excluding RESIGN)."""
        if self.done:
            return []
        ret: list[int] = []
        for x in range(self.board_size):
            for y in range(self.board_size):
                if self._is_legal_move(x, y, self.turn):
                    ret.append(x * self.board_size + y)
        num_points = self.board_size * self.board_size
        if self._pass_is_legal():
            ret.append(num_points)
        if self.remaining_coupons > 0:
            ret.append(num_points + 1)
        return ret

    def get_game_state(self) -> GameState:
        """Returns a GameState view of the current position."""
        return GameState(self.board, self.turn, self.most_recent_action)

    def get_legal_moves(self) -> list[Action]:
        """Returns all legal Action objects including PASS/COUPON/RESIGN."""
        if self.done:
            return []
        legals: list[Action] = []
        if self._pass_is_legal():
            legals.append(Action(self.turn, macros.PASS))
        if self.remaining_coupons > 0:
            legals.append(Action(self.turn, macros.COUPON))
        legals.append(Action(self.turn, macros.RESIGN))
        for x in range(self.board_size):
            for y in range(self.board_size):
                if self._is_legal_move(x, y):
                    legals.append(Action(self.turn, macros.PLAY, x, y))
        return legals

    def move(self, action: Action) -> None:
        """Applies a legal action to the game state.

        Args:
            action: Legal action for the current player.

        Raises:
            ValueError: If ``action`` is illegal.
        """
        if not self.is_legal_action(action):
            raise ValueError(f"Illegal action played: {action}")
        color, action_type, x1, y1 = action.get_info()
        self.turns += 1
        self.turn = -self.turn
        if action_type == macros.RESIGN:
            self.done = True
            self.winner = self.turn
            self.ko_point = (-1, -1)
            self.most_recent_action = action
            return

        self.prev_board = [row[:] for row in self.board]
        self.prev_game_state = GameState(
            [row[:] for row in self.prev_board], color, self.most_recent_action
        )
        self.most_recent_action = action

        if action_type == macros.PASS:
            self.passes += 1
            if self.passes >= 2:
                self.done = True
                self._set_winner_from_score()
                self.ko_point = (-1, -1)
                return
            self.ko_point = (-1, -1)
        elif action_type == macros.COUPON:
            delta = (
                self.top_coupon if color == macros.BLACK else -self.top_coupon
            )
            self.coupon_score_diff = _to_f32(self.coupon_score_diff + delta)
            self.remaining_coupons -= 1
            if self.remaining_coupons > 0:
                next_top = _to_f32(self.top_coupon - self.coupon_step)
                self.top_coupon = 0.0 if next_top < _ZERO_SNAP_EPS else next_top
            else:
                self.top_coupon = 0.0
                self.coupon_step = 0.0
            self.passes = 0
            self.ko_point = (-1, -1)
        else:
            if x1 is None or y1 is None:
                raise ValueError("PLAY action requires non-None coordinates.")
            self.passes = 0
            self.board[x1][y1] = color
            captured_count, last_captured_xy = self._remove_neighbor_dead(
                x1, y1, color
            )
            self.ko_point = (
                (-1, -1)
                if captured_count != 1 or self.turns >= macros.MAX_GAME_LENGTH
                else self._check_ko_point(last_captured_xy)
            )

        if self.gui and self.viewer is not None:
            self.viewer.update_from_state(self.get_game_state())
        if self.turns >= macros.MAX_GAME_LENGTH:
            self.done = True
            self._set_winner_from_score()
            self.ko_point = (-1, -1)


def board_ownership(state: Game) -> Any:
    """Returns Tromp-Taylor ownership ``int8`` array for ``state``."""
    return state.ownership()


def main() -> None:
    """Plays a random visual game on a 7x7 board."""
    demo_game = Game(board_size=7, gui=True)
    while not demo_game.done:
        legal_moves = demo_game.get_legal_moves()
        demo_game.move(random.choice(legal_moves))
        time.sleep(0.25)


if __name__ == "__main__":
    main()
