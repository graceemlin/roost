"""Monte Carlo Tree Search player implementation in Python."""

import collections
from collections.abc import Callable
import math
from typing import Any

import numpy as np

import game
import macros
import player


def to_action(move: int, turn: int) -> game.Action:
    """Converts a policy index into a Game Action.

    Args:
        move: Policy index in ``[0, macros.NUM_ACTIONS - 1]``.
        turn: Color of the player making the move.

    Returns:
        Corresponding Action object.
    """
    if move == macros.PASS_ACTION_INDEX:
        return game.Action(turn, macros.PASS)
    if move == macros.COUPON_ACTION_INDEX:
        return game.Action(turn, macros.COUPON)
    return game.Action(
        turn,
        macros.PLAY,
        move // macros.BOARD_SIZE,
        move % macros.BOARD_SIZE,
    )


def from_action(action: game.Action) -> int:
    """Converts a non-resign Action into its integer policy index.

    Args:
        action: PLAY, PASS, or COUPON Action.

    Returns:
        Integer policy index.

    Raises:
        ValueError: If ``action`` is not a PLAY, PASS, or COUPON action.
    """
    if action.type == macros.PASS:
        return macros.PASS_ACTION_INDEX
    if action.type == macros.COUPON:
        return macros.COUPON_ACTION_INDEX
    if action.type != macros.PLAY or action.x is None or action.y is None:
        raise ValueError(f"Unsupported action for policy index: {action}")
    return action.x * macros.BOARD_SIZE + action.y


class DummyNode:
    """Sentinel parent node for the MCTS root."""

    def __init__(self) -> None:
        self.parent: Any = None
        self.child_total_value: dict[int, float] = collections.defaultdict(
            float
        )
        self.child_number_visits: dict[int, float] = collections.defaultdict(
            float
        )


class UCTNode:
    """Single node in the Python PUCT search tree."""

    def __init__(
        self,
        state: game.Game,
        move: int | None,
        parent: Any = None,
    ) -> None:
        self.game = state
        self.move = move
        self.is_expanded = False
        self.parent = parent
        self.children: dict[int, UCTNode] = {}
        self.child_priors = np.zeros([macros.INPUT], dtype=np.float32)
        self.child_total_value = np.zeros([macros.INPUT], dtype=np.float32)
        self.child_number_visits = np.zeros([macros.INPUT], dtype=np.float32)
        self.action_idxes = self.game.action_idxs()

    @property
    def number_visits(self) -> float:
        """Returns visit count stored on the parent edge."""
        return float(self.parent.child_number_visits[self.move])

    @number_visits.setter
    def number_visits(self, value: float) -> None:
        self.parent.child_number_visits[self.move] = value

    @property
    def total_value(self) -> float:
        """Returns accumulated value stored on the parent edge."""
        return float(self.parent.child_total_value[self.move])

    @total_value.setter
    def total_value(self, value: float) -> None:
        self.parent.child_total_value[self.move] = value

    def child_q(self) -> Any:
        """Returns mean Q-value array for all children."""
        return self.child_total_value / (1.0 + self.child_number_visits)

    def child_u(self) -> Any:
        """Returns PUCT exploration bonus array for all children."""
        return math.sqrt(self.number_visits) * (
            np.abs(self.child_priors) / (1.0 + self.child_number_visits)
        )

    def best_child(self) -> int | None:
        """Selects the legal child index maximizing Q + U."""
        if not self.action_idxes:
            return None
        scores = self.child_q() + self.child_u()
        best_offset = int(np.argmax(scores[self.action_idxes]))
        return self.action_idxes[best_offset]

    def select_leaf(self) -> "UCTNode":
        """Traverses down the tree until reaching an unexpanded leaf."""
        current = self
        while current.is_expanded:
            best_move = current.best_child()
            if best_move is None:
                return current
            current = current.maybe_add_child(best_move)
        return current

    def add_dirichlet_noise(
        self,
        action_idxs: list[int],
        child_priors: Any,
    ) -> Any:
        """Mixes Dirichlet exploration noise into root legal priors."""
        valid_priors = child_priors[action_idxs]
        alpha = np.full([len(valid_priors)], 192.0, dtype=np.float32)
        noise = np.random.default_rng().dirichlet(alpha)
        child_priors[action_idxs] = 0.75 * valid_priors + 0.25 * noise
        return child_priors

    def expand(self, child_priors: Any) -> None:
        """Expands this leaf node with masked policy priors."""
        self.is_expanded = True
        action_idxs = self.game.action_idxs()
        priors = np.array(child_priors, dtype=np.float32, copy=True)
        if not action_idxs:
            self.is_expanded = False
        self.action_idxes = action_idxs
        legal_set = set(action_idxs)
        for idx, _ in enumerate(priors):
            if idx not in legal_set:
                priors[idx] = 0.0
        if self.parent is not None and self.parent.parent is None:
            priors = self.add_dirichlet_noise(action_idxs, priors)
        self.child_priors = priors

    def maybe_add_child(self, move: int) -> "UCTNode":
        """Lazily creates and caches the child UCTNode for ``move``."""
        if move not in self.children:
            copy_game = game.Game.from_other(self.game)
            copy_game.move(to_action(move, copy_game.turn))
            self.children[move] = UCTNode(copy_game, move, parent=self)
        return self.children[move]

    def backup(self, value_estimate: float) -> None:
        """Propagates a leaf value back up to the root."""
        current: Any = self
        while current.parent is not None:
            current.number_visits += 1.0
            if current.game.turn == macros.BLACK:
                current.total_value += -1.0 * value_estimate
            elif current.game.turn == macros.WHITE:
                current.total_value += 1.0 * value_estimate
            current = current.parent


class MCTSPlayer(player.Player):
    """Python MCTS player backed by a policy/value evaluator callable."""

    def __init__(
        self,
        board_size: int,
        color: int,
        evaluator: Callable[[game.Game], tuple[Any, float]],
        playouts: int = 50,
    ) -> None:
        super().__init__(board_size, color)
        self.evaluator = evaluator
        self.playouts = playouts

    def _mcts(self, state: game.Game) -> UCTNode:
        """Runs ``self.playouts`` simulations from ``state``."""
        root = UCTNode(state, move=None, parent=DummyNode())
        for _ in range(self.playouts):
            leaf = root.select_leaf()
            child_priors, value_estimate = self.evaluator(leaf.game)
            if leaf.game.done:
                leaf.backup(value_estimate)
                continue
            leaf.expand(child_priors)
            leaf.backup(value_estimate)
        return root

    def get_move(self, state: game.Game) -> game.Action:
        """Returns the most-visited move after MCTS search."""
        node = self._mcts(state)
        max_visits = node.child_number_visits.max()
        best_indices = np.flatnonzero(node.child_number_visits == max_visits)
        move_idx = int(np.random.default_rng().choice(best_indices))
        return to_action(move_idx, self.color)


def simple_mcts_evaluation(state: game.Game) -> tuple[Any, float]:
    """Uniform-prior score-ratio heuristic evaluator for testing MCTS.

    Args:
        state: Game state to evaluate.

    Returns:
        Tuple of ``(uniform_priors, value_estimate)``.
    """
    priors = np.full((macros.INPUT,), 1.0 / macros.INPUT, dtype=np.float32)
    if state.done:
        if state.winner == macros.BLACK:
            return priors, 1.0
        if state.winner == macros.WHITE:
            return priors, -1.0
        return priors, 0.0
    denom = float(state.board_size * state.board_size) + state.komi
    return priors, state.score() / denom
