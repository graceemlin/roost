"""Self-play and evaluation match runner in Python."""

from typing import Any

import numpy as np

import game
import macros
import mcts_player
import nn_player
import player


class Match:
    """Coordinates a full Environmental Go game between two Python players."""

    def __init__(
        self,
        player1: player.Player,
        player2: player.Player,
        board_size: int = macros.BOARD_SIZE,
        handi: int = 0,
        komi: float = 7.5,
        gui: bool = False,
        save_data: bool = False,
        coupon_config: game.CouponConfig | None = None,
    ) -> None:
        self.players = [player1, player2]
        self.game = game.Game(
            board_size,
            handi,
            komi,
            gui,
            coupon_config=coupon_config,
        )
        self.save_data = save_data
        self.states: list[Any] = []
        self.policies: list[Any] = []
        self.coupon_diffs: list[float] = []
        self.resigned = False

    def _extract_policy(
        self,
        active_player: player.Player,
        move: game.Action,
    ) -> Any:
        """Builds an 83-element float32 policy target from MCTS or action."""
        policy = np.zeros((macros.NUM_ACTIONS,), dtype=np.float32)
        if (
            isinstance(active_player, mcts_player.MCTSPlayer)
            and active_player.last_root is not None
        ):
            visits = np.asarray(
                active_player.last_root.child_number_visits,
                dtype=np.float32,
            )
            total_visits = float(np.sum(visits))
            if total_visits > 0.0:
                return visits / np.float32(total_visits)
        policy[mcts_player.from_action(move)] = np.float32(1.0)
        return policy

    def play(self) -> int:
        """Runs the match until termination and returns the winner color."""
        while not self.game.done:
            active_player = (
                self.players[0]
                if self.game.turn == macros.BLACK
                else self.players[1]
            )
            state_tensor = (
                nn_player.get_nn_input(self.game) if self.save_data else None
            )
            coupon_diff = self.game.coupon_score_diff
            move = active_player.get_move(self.game)
            if move.type == macros.RESIGN:
                self.resigned = True
            elif self.save_data and state_tensor is not None:
                self.states.append(state_tensor)
                self.policies.append(self._extract_policy(active_player, move))
                self.coupon_diffs.append(coupon_diff)
            self.game.move(move)
        return self.game.winner

    def get_train_data(self) -> tuple[Any, Any, Any, Any]:
        """Returns recorded ``(states, policies, wins, remaining_scores)``.

        Returns:
            4-tuple of float32 NumPy arrays with shapes ``(N, 9, 9, 9)``,
            ``(N, 83)``, ``(N,)``, and ``(N,)``. Remaining score targets equal
            ``(final_score - (coupon_score_diff - komi)) / macros.SCORE_SCALE``.

        Raises:
            RuntimeError: If ``save_data`` was not enabled or game unfinished.
        """
        if not self.save_data:
            raise RuntimeError("Match was created with save_data=False.")
        if not self.game.done:
            raise RuntimeError("Match has not finished.")
        if not self.states or self.resigned:
            return (
                np.zeros(
                    (
                        0,
                        macros.INPUT_CHANNELS,
                        self.game.board_size,
                        self.game.board_size,
                    ),
                    dtype=np.float32,
                ),
                np.zeros((0, macros.NUM_ACTIONS), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )
        win_val = 0.0
        if self.game.winner == macros.BLACK:
            win_val = 1.0
        elif self.game.winner == macros.WHITE:
            win_val = -1.0
        final_score = self.game.score()
        states_arr = np.stack(self.states, axis=0).astype(np.float32)
        policies_arr = np.stack(self.policies, axis=0).astype(np.float32)
        wins_arr = np.full((len(self.states),), win_val, dtype=np.float32)
        scores_arr = np.array(
            [
                (final_score - (diff - self.game.komi)) / macros.SCORE_SCALE
                for diff in self.coupon_diffs
            ],
            dtype=np.float32,
        )
        return states_arr, policies_arr, wins_arr, scores_arr


def main() -> None:
    """Runs a quick 10-game NN self-play smoke test."""
    black_wins = 0
    white_wins = 0
    for _ in range(10):
        current_match = Match(
            nn_player.NNPlayer(macros.BOARD_SIZE, macros.BLACK),
            nn_player.NNPlayer(macros.BOARD_SIZE, macros.WHITE),
        )
        winner = current_match.play()
        if winner == macros.BLACK:
            black_wins += 1
        elif winner == macros.WHITE:
            white_wins += 1
    print(f"black wins: {black_wins}; white wins: {white_wins}")


if __name__ == "__main__":
    main()
