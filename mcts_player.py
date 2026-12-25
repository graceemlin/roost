"""Monte Carlo Tree Search player implementation in Python."""

import collections
from collections.abc import Callable
import math
from typing import Any

import numpy as np

import game
import macros
import player

DEFAULT_C_SCORE: float = 0.15
DEFAULT_C_PUCT: float = 1.1
DEFAULT_C_FPU: float = 0.2
DEFAULT_ROOT_C_FPU: float = 0.1
# Mirrors kDefaultDynamicScoreUtilityWeight / kDynamicScoreUtilityScale (C++).
DEFAULT_C_SCORE_DYNAMIC: float = 0.3
DYNAMIC_SCORE_UTILITY_SCALE: float = 10.0

EvaluatorOutput = tuple[Any, float] | tuple[Any, float, float]


def compute_utility(
    win_value: float,
    total_score_points: float,
    c_score: float,
    score_only: bool = False,
    c_score_dynamic: float = 0.0,
    score_center: float = 0.0,
) -> float:
    """Computes KataGo-style dual utility or pure linear score utility.

    Args:
        win_value: Expected win outcome in ``[-1, 1]`` (Black perspective).
        total_score_points: Expected total final score in points (Black view).
        c_score: Non-negative weight on the bounded score-margin term.
        score_only: When True, ignores ``win_value`` and ``c_score`` and
            returns linear ``total_score_points / macros.SCORE_SCALE``.
        c_score_dynamic: Non-negative weight on the root-centered dynamic
            score term ``tanh((score - score_center) / 10)``.
        score_center: Root expected score (points, Black view) frozen at the
            start of the search.

    Returns:
        Scalar combined utility from Black's perspective.
    """
    if score_only:
        return total_score_points / macros.SCORE_SCALE
    utility = win_value
    if c_score != 0.0:
        utility += c_score * math.tanh(total_score_points / macros.SCORE_SCALE)
    if c_score_dynamic > 0.0:
        utility += c_score_dynamic * math.tanh(
            (total_score_points - score_center) / DYNAMIC_SCORE_UTILITY_SCALE
        )
    return utility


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
        self.child_total_win: dict[int | None, float] = collections.defaultdict(
            float
        )
        self.child_total_score: dict[int | None, float] = (
            collections.defaultdict(float)
        )
        self.child_number_visits: dict[int | None, float] = (
            collections.defaultdict(float)
        )


def _count_board_stones(state: game.Game) -> int:
    """Returns the number of non-empty intersections on ``state.board``."""
    return sum(1 for row in state.board for cell in row if cell != macros.EMPTY)


def _search_action_indices(state: game.Game, min_pass_stones: int) -> list[int]:
    """Returns legal action indices, masking PASS early when requested."""
    legal = state.action_idxs()
    if (
        min_pass_stones <= 0
        or len(legal) <= 1
        or _count_board_stones(state) >= min_pass_stones
    ):
        return legal
    filtered = [idx for idx in legal if idx != macros.PASS_ACTION_INDEX]
    return filtered if filtered else legal


class UCTNode:
    """Single node in the Python dual-utility PUCT search tree."""

    def __init__(
        self,
        state: game.Game,
        move: int | None,
        parent: Any = None,
        c_score: float = DEFAULT_C_SCORE,
        eval_mode: bool = False,
        score_only: bool = False,
        min_pass_stones: int = 0,
        c_score_dynamic: float = 0.0,
        score_center: float = 0.0,
    ) -> None:
        self.game = state
        self.move = move
        self.is_expanded = False
        self.parent = parent
        self.c_score = c_score
        self.eval_mode = eval_mode
        self.score_only = score_only
        self.min_pass_stones = min_pass_stones
        self.c_score_dynamic = c_score_dynamic
        self.score_center = score_center
        self.nn_win: float = 0.0
        self.nn_score: float = 0.0
        self.children: dict[int, UCTNode] = {}
        self.child_priors = np.zeros([macros.NUM_ACTIONS], dtype=np.float32)
        self.child_total_win = np.zeros([macros.NUM_ACTIONS], dtype=np.float32)
        self.child_total_score = np.zeros(
            [macros.NUM_ACTIONS], dtype=np.float32
        )
        self.child_number_visits = np.zeros(
            [macros.NUM_ACTIONS], dtype=np.float32
        )
        self.action_idxes = _search_action_indices(self.game, min_pass_stones)

    @property
    def number_visits(self) -> float:
        """Returns visit count stored on the parent edge."""
        return float(self.parent.child_number_visits[self.move])

    @number_visits.setter
    def number_visits(self, value: float) -> None:
        self.parent.child_number_visits[self.move] = value

    @property
    def total_win(self) -> float:
        """Returns accumulated Black-perspective win value on parent edge."""
        return float(self.parent.child_total_win[self.move])

    @total_win.setter
    def total_win(self, value: float) -> None:
        self.parent.child_total_win[self.move] = value

    @property
    def total_score(self) -> float:
        """Returns accumulated Black-perspective total score on parent edge."""
        return float(self.parent.child_total_score[self.move])

    @total_score.setter
    def total_score(self, value: float) -> None:
        self.parent.child_total_score[self.move] = value

    def mean_win(self) -> float:
        """Returns mean Black-perspective win value at this node."""
        visits = self.number_visits
        return self.total_win / visits if visits > 0.0 else 0.0

    def mean_score(self) -> float:
        """Returns mean Black-perspective total score in points at this node."""
        visits = self.number_visits
        return self.total_score / visits if visits > 0.0 else 0.0

    def _utility(self, win_value: float, total_score: float) -> float:
        """Black-perspective search utility incl. the dynamic score term."""
        return compute_utility(
            win_value,
            total_score,
            self.c_score,
            self.score_only,
            self.c_score_dynamic,
            self.score_center,
        )

    def _edge_utility(self, move_idx: int, sign: float) -> float:
        """Computes player-perspective mean Q-utility for a visited edge."""
        visits = float(self.child_number_visits[move_idx])
        q_win = float(self.child_total_win[move_idx]) / visits
        q_score = float(self.child_total_score[move_idx]) / visits
        return sign * self._utility(q_win, q_score)

    def _terminal_pass_utility(self, sign: float) -> float:
        """Exact player-perspective utility of a game-ending second pass."""
        final_score = self.game.score()
        win_val = 0.0
        if final_score > game.SCORE_WIN_EPS:
            win_val = 1.0
        elif final_score < -game.SCORE_WIN_EPS:
            win_val = -1.0
        return sign * self._utility(win_val, final_score)

    def best_child(self) -> int | None:
        """Selects the legal child index maximizing player-perspective PUCT."""
        if not self.action_idxes:
            return None
        sign = 1.0 if self.game.turn == macros.BLACK else -1.0
        sqrt_term = math.sqrt(max(self.number_visits, 1.0))
        explored_p = sum(
            float(self.child_priors[idx])
            for idx in self.action_idxes
            if self.child_number_visits[idx] > 0.0
        )
        # Anchor FPU to max(raw NN, running mean): a blundering child cannot
        # drag sibling FPU down, while an upward turn-flip jump cannot freeze
        # FPU below children and lock out siblings. Use lighter (non-zero) FPU
        # reduction at root so PCR explores siblings without spraying 1 each.
        parent_nn_u = sign * self._utility(self.nn_win, self.nn_score)
        node_mean_u = sign * self._utility(self.mean_win(), self.mean_score())
        fpu_base = max(parent_nn_u, node_mean_u)
        is_root = self.parent is None or isinstance(self.parent, DummyNode)
        c_fpu = DEFAULT_ROOT_C_FPU if is_root else DEFAULT_C_FPU
        fpu_term = fpu_base - c_fpu * math.sqrt(explored_p)
        if not self.score_only:
            fpu_term = max(fpu_term, -1.0 - self.c_score - self.c_score_dynamic)

        best_idx = self.action_idxes[0]
        best_u = -math.inf
        for idx in self.action_idxes:
            visits = float(self.child_number_visits[idx])
            if visits > 0.0:
                q_term = self._edge_utility(idx, sign)
            elif idx == macros.PASS_ACTION_INDEX and self.game.passes >= 1:
                # A second consecutive pass ends the game: value it exactly.
                q_term = self._terminal_pass_utility(sign)
            else:
                q_term = fpu_term
            u_val = q_term + DEFAULT_C_PUCT * float(
                self.child_priors[idx]
            ) * sqrt_term / (1.0 + visits)
            if u_val > best_u:
                best_u = u_val
                best_idx = idx
        return best_idx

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
        if not action_idxs:
            return child_priors
        valid_priors = child_priors[action_idxs]
        alpha_val = max(0.03, 10.83 / float(len(action_idxs)))
        alpha = np.full([len(valid_priors)], alpha_val, dtype=np.float32)
        noise = np.random.default_rng().dirichlet(alpha)
        child_priors[action_idxs] = 0.75 * valid_priors + 0.25 * noise
        return child_priors

    def expand(
        self,
        child_priors: Any,
        win_val: float = 0.0,
        total_score: float = 0.0,
    ) -> None:
        """Expands this leaf node with masked and normalized legal priors."""
        action_idxs = self.action_idxes
        self.is_expanded = bool(action_idxs)
        self.nn_win = float(win_val)
        self.nn_score = float(total_score)

        raw = np.asarray(child_priors, dtype=np.float32)
        if raw.shape != (macros.NUM_ACTIONS,):
            raise ValueError(
                f"Expected policy of shape ({macros.NUM_ACTIONS},), "
                f"got {raw.shape}."
            )
        priors = np.zeros([macros.NUM_ACTIONS], dtype=np.float32)
        if action_idxs:
            raw_legal = raw[action_idxs]
            finite_legal = np.where(np.isfinite(raw_legal), raw_legal, 0.0)
            legal_vals = np.maximum(finite_legal, 0.0)
            total = float(legal_vals.sum())
            if math.isfinite(total) and total > 1e-8:
                priors[action_idxs] = legal_vals / total
            else:
                priors[action_idxs] = 1.0 / float(len(action_idxs))
            if (
                not self.eval_mode
                and self.parent is not None
                and self.parent.parent is None
            ):
                priors = self.add_dirichlet_noise(action_idxs, priors)
        self.child_priors = priors

    def maybe_add_child(self, move: int) -> "UCTNode":
        """Lazily creates and caches the child UCTNode for ``move``."""
        if move not in self.children:
            copy_game = game.Game.from_other(self.game)
            copy_game.move(to_action(move, copy_game.turn))
            self.children[move] = UCTNode(
                copy_game,
                move,
                parent=self,
                c_score=self.c_score,
                eval_mode=self.eval_mode,
                score_only=self.score_only,
                min_pass_stones=self.min_pass_stones,
                c_score_dynamic=self.c_score_dynamic,
                score_center=self.score_center,
            )
        return self.children[move]

    def backup(self, win_value: float, total_score: float) -> None:
        """Propagates Black-perspective (win, total_score) up to the root."""
        current: Any = self
        while current.parent is not None:
            current.number_visits += 1.0
            current.total_win += win_value
            current.total_score += total_score
            current = current.parent


class MCTSPlayer(player.Player):
    """Python MCTS player backed by a dual-head policy/value/score evaluator."""

    def __init__(
        self,
        board_size: int,
        color: int,
        evaluator: Callable[[game.Game], EvaluatorOutput],
        playouts: int = 50,
        c_score: float = DEFAULT_C_SCORE,
        eval_mode: bool = False,
        score_only: bool = False,
        min_pass_stones: int = 0,
        c_score_dynamic: float = 0.0,
    ) -> None:
        if playouts < 1:
            raise ValueError("playouts must be >= 1.")
        if not math.isfinite(c_score) or c_score < 0.0:
            raise ValueError("c_score must be finite and non-negative.")
        if not math.isfinite(c_score_dynamic) or c_score_dynamic < 0.0:
            raise ValueError("c_score_dynamic must be finite and non-negative.")
        max_stones = board_size * board_size
        if min_pass_stones < 0 or min_pass_stones > max_stones:
            raise ValueError(
                f"min_pass_stones must be in [0, {max_stones}], "
                f"got {min_pass_stones}."
            )
        super().__init__(board_size, color)
        self.evaluator = evaluator
        self.playouts = playouts
        self.c_score = c_score
        self.eval_mode = eval_mode
        self.score_only = score_only
        self.min_pass_stones = min_pass_stones
        self.c_score_dynamic = c_score_dynamic
        self.last_root: UCTNode | None = None

    def _evaluate_leaf(self, state: game.Game) -> tuple[Any, float, float]:
        """Evaluates ``state``, returning ``(priors, win_val, total_score)``."""
        if state.done:
            win_val = 0.0
            if state.winner == macros.BLACK:
                win_val = 1.0
            elif state.winner == macros.WHITE:
                win_val = -1.0
            return (
                np.zeros([macros.NUM_ACTIONS], dtype=np.float32),
                win_val,
                state.score(),
            )
        result = self.evaluator(state)
        if len(result) == 3:
            priors, raw_win, raw_score = result
            win_val = float(raw_win)
            score_mean = float(raw_score)
            if not math.isfinite(win_val) or not math.isfinite(score_mean):
                raise ValueError(
                    "Evaluator returned non-finite win value or score mean."
                )
            total_score = score_mean * macros.SCORE_SCALE + (
                state.coupon_score_diff - state.komi
            )
            f32_max = float(np.finfo(np.float32).max)
            if not math.isfinite(total_score) or abs(total_score) > f32_max:
                raise ValueError(
                    "Evaluator score_mean overflowed finite range."
                )
            return priors, win_val, float(total_score)
        priors, raw_win = result
        win_val = float(raw_win)
        if not math.isfinite(win_val):
            raise ValueError("Evaluator returned non-finite win value.")
        return priors, win_val, 0.0

    def _mcts(self, state: game.Game) -> UCTNode:
        """Runs ``self.playouts`` simulations from ``state``."""
        root = UCTNode(
            state,
            move=None,
            parent=DummyNode(),
            c_score=self.c_score,
            eval_mode=self.eval_mode,
            score_only=self.score_only,
            min_pass_stones=self.min_pass_stones,
            c_score_dynamic=self.c_score_dynamic,
        )
        for playout in range(self.playouts):
            leaf = root.select_leaf()
            child_priors, win_val, total_score = self._evaluate_leaf(leaf.game)
            if leaf.game.done:
                leaf.backup(win_val, total_score)
                continue
            leaf.expand(child_priors, win_val, total_score)
            leaf.backup(win_val, total_score)
            if playout == 0 and leaf is root:
                # Freeze the dynamic-utility center at the root's expected
                # score (matches C++ MCTSPlayer::get_move); children created
                # afterwards inherit it.
                root.score_center = root.nn_score
        self.last_root = root
        return root

    def get_move(self, state: game.Game) -> game.Action:
        """Returns the best legal move after MCTS search."""
        if state.done:
            raise ValueError("get_move called on finished game.")
        node = self._mcts(state)
        legal = node.action_idxes
        sign = 1.0 if state.turn == macros.BLACK else -1.0
        best_idx = legal[0]
        max_visits = -1.0
        best_tie = -math.inf
        for idx in legal:
            visits = float(node.child_number_visits[idx])
            tie_score = (
                sign
                * node._utility(
                    float(node.child_total_win[idx]) / visits,
                    float(node.child_total_score[idx]) / visits,
                )
                if visits > 0.0
                else float(node.child_priors[idx])
            )
            if visits > max_visits or (
                visits == max_visits and tie_score > best_tie
            ):
                best_idx = idx
                max_visits = visits
                best_tie = tie_score
        return to_action(best_idx, state.turn)


_UNIFORM_PRIORS = np.full(
    (macros.NUM_ACTIONS,), 1.0 / macros.NUM_ACTIONS, dtype=np.float32
)
_UNIFORM_PRIORS.setflags(write=False)


def _stack_baseline(
    top_coupon: float, coupon_step: float, num_coupons: int
) -> float:
    """Computes exact alternating-sum value of an arithmetic coupon stack."""
    total = 0.0
    cur = top_coupon
    sign = 1.0
    for _ in range(num_coupons):
        total += sign * cur
        cur = max(0.0, cur - coupon_step)
        sign = -sign
    return total


def simple_mcts_evaluation(state: game.Game) -> tuple[Any, float, float]:
    """Uniform-prior heuristic evaluator returning (priors, win, score_mean).

    Includes the alternating-sum coupon stack baseline so mixed-depth subtrees
    stay consistent with the remaining-score target.

    Args:
        state: Game state to evaluate.

    Returns:
        Tuple of ``(uniform_priors, win_estimate, remaining_score_normalized)``.
    """
    score = state.score()
    area_diff = score - (state.coupon_score_diff - state.komi)
    if state.done:
        remaining_score = area_diff / macros.SCORE_SCALE
        if state.winner == macros.BLACK:
            return _UNIFORM_PRIORS, 1.0, float(remaining_score)
        if state.winner == macros.WHITE:
            return _UNIFORM_PRIORS, -1.0, float(remaining_score)
        return _UNIFORM_PRIORS, 0.0, float(remaining_score)
    base = _stack_baseline(
        state.top_coupon, state.coupon_step, state.remaining_coupons
    )
    rem_stack = base if state.turn == macros.BLACK else -base
    remaining_score = (area_diff + rem_stack) / macros.SCORE_SCALE
    denom = float(state.board_size * state.board_size) + abs(state.komi) + 1.0
    win_est = max(-1.0, min(1.0, (score + rem_stack) / denom))
    return _UNIFORM_PRIORS, float(win_est), float(remaining_score)
