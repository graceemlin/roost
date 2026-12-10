"""Python reference Go game engine mirroring C++ GameState."""

import copy
import random
import time

import display
import macros

_NEIGHBORS: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))


class Action:
    """Represents a player action (play, pass, or resign)."""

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

    def __str__(self) -> str:
        if self.type == macros.PASS:
            return "PASS"
        if self.type == macros.RESIGN:
            return "RESIGN"
        return f"PLAY ({self.x}, {self.y})"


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
    """Mutable Go board state and rules engine."""

    def __init__(
        self,
        board_size: int = macros.BOARD_SIZE,
        handi: int = 0,
        komi: float = 0.0,
        gui: bool = False,
    ) -> None:
        self.board_size = board_size
        self.komi = komi
        self.handi = handi
        self.board: list[list[int]] = [
            [macros.EMPTY for _ in range(board_size)] for _ in range(board_size)
        ]
        self.done = False
        self.winner = macros.EMPTY
        self.turn = macros.BLACK
        self.turns = 0
        self.most_recent_action: Action | None = None
        self.prev_game_state = self.get_game_state()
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
        return_copy = cls(other.board_size, other.handi, other.komi, gui=False)
        for key, value in other.__dict__.items():
            if key not in {"gui", "viewer"}:
                setattr(return_copy, key, copy.deepcopy(value))
        return return_copy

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

    def _remove_neighbor_dead(self, x1: int, y1: int, color: int) -> None:
        """Removes captured opposing chains adjacent to (x1, y1)."""
        for dx, dy in _NEIGHBORS:
            nx, ny = x1 + dx, y1 + dy
            if (
                0 <= nx < self.board_size
                and 0 <= ny < self.board_size
                and self.board[nx][ny] == -color
            ):
                self._start_dfs(nx, ny, -color)
                if self._liberties == 0:
                    for stone_x, stone_y in self._chain:
                        self.board[stone_x][stone_y] = macros.EMPTY

    def _is_legal_move(
        self,
        x1: int,
        y1: int,
        color: int | None = None,
    ) -> bool:
        """Checks whether playing a stone at (x1, y1) is legal."""
        if color is None:
            color = self.turn
        if self.board[x1][y1] != macros.EMPTY:
            return False
        original_board = copy.deepcopy(self.board)
        self.board[x1][y1] = color
        self._remove_neighbor_dead(x1, y1, color)
        self._start_dfs(x1, y1, color)
        # Upstream Tetris Go rule (removed in Phase 1).
        if self._liberties == 0 or len(self._chain) == 4:
            self.board = original_board
            return False
        self.turn = -self.turn
        repeats_prev = self.get_game_state() == self.prev_game_state
        self.turn = -self.turn
        self.board = original_board
        return not repeats_prev

    def score(self) -> float:
        """Scores the board using Tromp-Taylor area scoring.

        Returns:
            Signed score from Black's perspective (``black - white - komi``).
        """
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
        white_score = 0
        black_score = 0
        for x in range(self.board_size):
            for y in range(self.board_size):
                if self._white_reachable[x][y]:
                    if not self._black_reachable[x][y]:
                        white_score += 1
                elif self._black_reachable[x][y]:
                    black_score += 1
        if white_score + self.komi > black_score:
            self.winner = macros.WHITE
        elif white_score + self.komi < black_score:
            self.winner = macros.BLACK
        else:
            self.winner = macros.EMPTY
        return float(black_score - white_score) - self.komi

    def is_legal_action(self, action: Action) -> bool:
        """Returns True if ``action`` is legal in the current state."""
        if self.done:
            return False
        color, action_type, x, y = action.get_info()
        if color != self.turn:
            return False
        if action_type in (macros.PASS, macros.RESIGN):
            return True
        if action_type != macros.PLAY or x is None or y is None:
            return False
        return self._is_legal_move(x, y, color)

    def action_idxs(self) -> list[int]:
        """Returns sorted legal policy indices (excluding RESIGN)."""
        if self.done:
            return []
        ret: list[int] = []
        for x in range(self.board_size):
            for y in range(self.board_size):
                if self.is_legal_action(Action(self.turn, macros.PLAY, x, y)):
                    ret.append(x * self.board_size + y)
        ret.append(self.board_size * self.board_size)
        return ret

    def get_game_state(self) -> GameState:
        """Returns a GameState view of the current position."""
        return GameState(self.board, self.turn, self.most_recent_action)

    def get_legal_moves(self) -> list[Action]:
        """Returns all legal Action objects including PASS and RESIGN."""
        if self.done:
            return []
        legals = [
            Action(self.turn, macros.PASS),
            Action(self.turn, macros.RESIGN),
        ]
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
        self.prev_game_state = copy.deepcopy(self.get_game_state())
        color, action_type, x1, y1 = action.get_info()
        if action_type == macros.RESIGN:
            self.done = True
            self.winner = -color
            return
        if action_type == macros.PASS:
            self.turn = -self.turn
            if (
                self.most_recent_action is not None
                and self.most_recent_action.type == macros.PASS
            ):
                self.done = True
                self.score()
            self.most_recent_action = action
            return
        if x1 is None or y1 is None:
            raise ValueError("PLAY action requires non-None coordinates.")
        self.most_recent_action = action
        self.board[x1][y1] = color
        self.turn = -self.turn
        self._remove_neighbor_dead(x1, y1, color)
        if self.gui and self.viewer is not None:
            self.viewer.update_from_state(self.get_game_state())
        self.turns += 1
        if self.turns >= macros.MAX_GAME_LENGTH:
            self.done = True
            self.score()


def main() -> None:
    """Plays a random visual game on a 7x7 board."""
    demo_game = Game(board_size=7, gui=True)
    while not demo_game.done:
        legal_moves = demo_game.get_legal_moves()
        demo_game.move(random.choice(legal_moves))
        time.sleep(0.25)


if __name__ == "__main__":
    main()
