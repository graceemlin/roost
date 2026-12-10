"""Neural-network feature encoder and MCTS player wrapper in Python."""

from typing import Any

import numpy as np
import torch

import game
import macros
import mcts_player
import net


def get_nn_input(state: game.Game) -> Any:
    """Encodes a Game state into the 5-channel float32 tensor input.

    Args:
        state: Current game state.

    Returns:
        NumPy float32 array of shape ``(5, board_size, board_size)``.
    """
    board_size = state.board_size
    ret = np.zeros((5, board_size, board_size), dtype=np.float32)
    cur = state.turn
    opp = -state.turn
    for i in range(board_size):
        for j in range(board_size):
            if state.board[i][j] == cur:
                ret[0][i][j] = 1.0
            elif state.board[i][j] == opp:
                ret[1][i][j] = 1.0
            if state.prev_game_state.board[i][j] == cur:
                ret[2][i][j] = 1.0
            elif state.prev_game_state.board[i][j] == opp:
                ret[3][i][j] = 1.0
            if cur == macros.BLACK:
                ret[4][i][j] = 1.0
    return ret


def evaluate(state: game.Game, model: Any) -> tuple[Any, float]:
    """Runs a forward pass of ``model`` on ``state``.

    Args:
        state: Current game state.
        model: PyTorch neural network module.

    Returns:
        Tuple of ``(policy_logits, value_estimate)``.
    """
    with torch.no_grad():
        policy, value = model(torch.from_numpy(get_nn_input(state)))
    return policy[0].numpy(), float(value[0][0].item())


class NNPlayer(mcts_player.MCTSPlayer):
    """MCTS player backed by a PyTorch ResNet evaluator."""

    def __init__(
        self,
        board_size: int,
        color: int,
        playouts: int = 50,
    ) -> None:
        self.model = net.Net(board_size, 32, 4)
        self.model.eval()
        super().__init__(
            board_size,
            color,
            lambda state: evaluate(state, self.model),
            playouts,
        )
