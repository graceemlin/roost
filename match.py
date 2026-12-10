"""Self-play and evaluation match runner in Python."""

from typing import Any

import game
import macros
import mcts_player
import nn_player
import player


class Match:
    """Coordinates a full game between two Python Player instances."""

    def __init__(
        self,
        player1: player.Player,
        player2: player.Player,
        board_size: int = macros.BOARD_SIZE,
        handi: int = 0,
        komi: float = 7.5,
        gui: bool = True,
        save_data: bool = False,
    ) -> None:
        self.players = [player1, player2]
        self.game = game.Game(board_size, handi, komi, gui)
        self.save_data = save_data
        self.states: list[Any] = []
        self.actions: list[int] = []

    def play(self) -> int:
        """Runs the match until termination and returns the winner color."""
        while not self.game.done:
            if self.game.turn == macros.BLACK:
                move = self.players[0].get_move(self.game)
            else:
                move = self.players[1].get_move(self.game)
            if self.save_data:
                self.states.append(nn_player.get_nn_input(self.game))
                self.actions.append(mcts_player.from_action(move))
            self.game.move(move)
        return self.game.winner

    def get_train_data(self) -> tuple[list[Any], list[int], int]:
        """Returns recorded ``(states, actions, winner)`` tuples.

        Raises:
            RuntimeError: If ``save_data`` was not enabled.
        """
        if not self.save_data:
            raise RuntimeError("Match was created with save_data=False.")
        return self.states, self.actions, self.game.winner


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
