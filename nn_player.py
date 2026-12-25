"""Neural-network feature encoder and MCTS player wrapper in Python."""

from typing import Any

import numpy as np

import game
import macros
import mcts_player

try:
    import torch

    import net
except ImportError:
    torch = None  # type: ignore[assignment]
    net = None  # type: ignore[assignment]


def get_nn_input(state: game.Game) -> Any:
    """Encodes a non-terminal Game state into the 9-channel float32 tensor.

    Channel layout (bit-for-bit aligned with C++ ``EncodeFeatures``):
      0: Current player stones at ``t`` (1.0 / 0.0).
      1: Opponent stones at ``t`` (1.0 / 0.0).
      2: Current player stones at ``t - 1`` (1.0 / 0.0).
      3: Opponent stones at ``t - 1`` (1.0 / 0.0).
      4: Turn color (1.0 if Black to move, 0.0 if White).
      5: ``top_coupon / COUPON_SCALE`` if ``remaining_coupons > 0`` else 0.0.
      6: ``coupon_step / COUPON_SCALE`` if ``remaining_coupons > 0`` else 0.0.
      7: 1.0 if ``remaining_coupons > 0`` else 0.0.
      8: ``clip((coupon_score_diff - komi) / SCORE_SCALE, -3.0, 3.0)`` (Black
         perspective).

    Args:
        state: Current non-terminal Environmental Go game state.

    Returns:
        NumPy float32 array of shape ``(9, board_size, board_size)``.

    Raises:
        ValueError: If ``state.done`` is True.
    """
    if state.done:
        raise ValueError("get_nn_input called on finished Game.")

    board_size = state.board_size
    ret = np.zeros(
        (macros.INPUT_CHANNELS, board_size, board_size), dtype=np.float32
    )
    cur = state.turn
    opp = -state.turn
    for row in range(board_size):
        for col in range(board_size):
            stone = state.board[row][col]
            if stone == cur:
                ret[0, row, col] = 1.0
            elif stone == opp:
                ret[1, row, col] = 1.0
            prev_stone = state.prev_board[row][col]
            if prev_stone == cur:
                ret[2, row, col] = 1.0
            elif prev_stone == opp:
                ret[3, row, col] = 1.0

    if cur == macros.BLACK:
        ret[4, :, :] = np.float32(1.0)

    if state.remaining_coupons > 0:
        coupon_scale = np.float32(macros.COUPON_SCALE)
        ret[5, :, :] = np.float32(state.top_coupon) / coupon_scale
        ret[6, :, :] = np.float32(state.coupon_step) / coupon_scale
        ret[7, :, :] = np.float32(1.0)

    lead_diff = np.float32(state.coupon_score_diff) - np.float32(state.komi)
    raw_lead = lead_diff / np.float32(macros.SCORE_SCALE)
    clip_limit = np.float32(macros.SCORE_CLIP_LIMIT)
    ret[8, :, :] = np.clip(raw_lead, -clip_limit, clip_limit)
    return ret


def evaluate(state: game.Game, model: Any) -> tuple[Any, float, float]:
    """Runs a forward pass of ``model`` on ``state`` (or exact terminal eval).

    Args:
        state: Current Environmental Go game state (terminal or non-terminal).
        model: PyTorch dual-head neural network module.

    Returns:
        Tuple of ``(policy, win_value, score_mean)`` where ``score_mean`` is
        normalized remaining score
        ``(final_score - (coupon_score_diff - komi)) / 20``.

    Raises:
        ImportError: If PyTorch is not installed for a non-terminal state.
    """
    if state.done:
        num_actions = state.board_size * state.board_size + 2
        terminal_value = 0.0
        if state.winner == macros.BLACK:
            terminal_value = 1.0
        elif state.winner == macros.WHITE:
            terminal_value = -1.0
        remaining_score = float(
            (state.score() - (state.coupon_score_diff - state.komi))
            / macros.SCORE_SCALE
        )
        return (
            np.zeros((num_actions,), dtype=np.float32),
            terminal_value,
            remaining_score,
        )

    if torch is None:
        raise ImportError("PyTorch is required for neural network evaluation.")
    input_tensor = torch.from_numpy(get_nn_input(state)).unsqueeze(0)
    if hasattr(model, "parameters"):
        first_param = next(model.parameters(), None)
        if first_param is not None:
            input_tensor = input_tensor.to(first_param.device)
    was_training = bool(getattr(model, "training", False))
    if was_training:
        model.eval()
    try:
        with torch.no_grad():
            policy_logits, win_value, score_mean = model(input_tensor)
            policy_probs = torch.softmax(policy_logits, dim=1)
    finally:
        if was_training:
            model.train()
    return (
        policy_probs[0].detach().cpu().numpy(),
        float(win_value[0][0].item()),
        float(score_mean[0][0].item()),
    )


class NNPlayer(mcts_player.MCTSPlayer):
    """MCTS player backed by a PyTorch dual-head ResNet evaluator."""

    def __init__(
        self,
        board_size: int,
        color: int,
        playouts: int = 50,
        c_score: float = mcts_player.DEFAULT_C_SCORE,
        eval_mode: bool = False,
        score_only: bool = False,
        min_pass_stones: int = 0,
    ) -> None:
        if net is None:
            raise ImportError("PyTorch is required to instantiate NNPlayer.")
        self.model = net.Net(board_size, 32, 4)
        self.model.eval()
        super().__init__(
            board_size,
            color,
            lambda state: evaluate(state, self.model),
            playouts=playouts,
            c_score=c_score,
            eval_mode=eval_mode,
            score_only=score_only,
            min_pass_stones=min_pass_stones,
        )
