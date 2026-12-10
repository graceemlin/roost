"""Alpha-beta minimax baseline player for Python Roost."""

from collections.abc import Callable
import random

import game
import macros
import player


class MinimaxPlayer(player.Player):
    """Depth-limited alpha-beta minimax player."""

    def __init__(
        self,
        board_size: int,
        color: int,
        evaluator: Callable[[game.Game], float],
        depth: int = 2,
    ) -> None:
        super().__init__(board_size, color)
        self.evaluator = evaluator
        self.depth = depth

    def _max(
        self,
        state: game.Game,
        depth: int,
        goal: int,
        alpha: float,
        beta: float,
    ) -> tuple[float, game.Action | None]:
        """Maximizing search node (Black)."""
        if depth == goal or state.done:
            return self.evaluator(state), None
        legal_moves = state.get_legal_moves()
        random.shuffle(legal_moves)
        if not legal_moves:
            return self.evaluator(state), None
        ret_value = macros.NEGINF - 1.0
        ret_move: game.Action | None = None
        for candidate in legal_moves:
            game_copy = game.Game.from_other(state)
            game_copy.move(candidate)
            val, _ = self._min(game_copy, depth + 1, goal, alpha, beta)
            if val > ret_value:
                ret_value = val
                ret_move = candidate
            if ret_value >= beta:
                return ret_value, ret_move
            alpha = max(alpha, ret_value)
        return ret_value, ret_move

    def _min(
        self,
        state: game.Game,
        depth: int,
        goal: int,
        alpha: float,
        beta: float,
    ) -> tuple[float, game.Action | None]:
        """Minimizing search node (White)."""
        if depth == goal or state.done:
            return self.evaluator(state), None
        legal_moves = state.get_legal_moves()
        random.shuffle(legal_moves)
        if not legal_moves:
            return self.evaluator(state), None
        ret_value = macros.INF + 1.0
        ret_move: game.Action | None = None
        for candidate in legal_moves:
            game_copy = game.Game.from_other(state)
            game_copy.move(candidate)
            val, _ = self._max(game_copy, depth + 1, goal, alpha, beta)
            if val < ret_value:
                ret_value = val
                ret_move = candidate
            if ret_value <= alpha:
                return ret_value, ret_move
            beta = min(beta, ret_value)
        return ret_value, ret_move

    def _minimax(self, state: game.Game, depth: int = 1) -> game.Action:
        """Runs alpha-beta search from the current player's perspective."""
        if self.color == macros.BLACK:
            _, move = self._max(state, 0, depth, macros.NEGINF, macros.INF)
        else:
            _, move = self._min(state, 0, depth, macros.NEGINF, macros.INF)
        if move is None:
            return game.Action(self.color, macros.PASS)
        return move

    def get_move(self, state: game.Game) -> game.Action:
        """Returns the best action found by minimax search."""
        return self._minimax(state, self.depth)


def simple_evaluation(state: game.Game) -> float:
    """Evaluates a game state using terminal win/loss or current score.

    Args:
        state: Game state to evaluate.

    Returns:
        Heuristic score from Black's perspective.
    """
    if state.done:
        if state.winner == macros.BLACK:
            return macros.INF
        if state.winner == macros.WHITE:
            return macros.NEGINF
        return 0.0
    return state.score()
