"""Abstract and baseline player implementations for Python Roost."""

import abc
import random

import game
import macros


class Player(abc.ABC):
    """Base interface for Python Go players."""

    def __init__(self, board_size: int, color: int) -> None:
        self.board_size = board_size
        self.color = color

    @abc.abstractmethod
    def get_move(self, state: game.Game) -> game.Action:
        """Selects a legal action for the current game state.

        Args:
            state: Current game state.

        Returns:
            Selected legal Action.
        """


class RandomPlayer(Player):
    """Player that selects uniformly among legal actions."""

    def get_move(self, state: game.Game) -> game.Action:
        """Returns a random legal action."""
        return random.choice(state.get_legal_moves())


class InputPlayer(Player):
    """Interactive terminal player reading moves from stdin."""

    def get_move(self, state: game.Game) -> game.Action:
        """Prompts until a valid legal action is entered."""
        while True:
            tokens = input().split(" ")
            if tokens[0] == "PASS":
                return game.Action(self.color, macros.PASS)
            if tokens[0] == "RESIGN":
                return game.Action(self.color, macros.RESIGN)
            if tokens[0] == "PLAY":
                if len(tokens) < 3:
                    print("bad format, try again")
                    continue
                try:
                    candidate_action = game.Action(
                        self.color,
                        macros.PLAY,
                        int(tokens[1]),
                        int(tokens[2]),
                    )
                except ValueError:
                    print("bad format, try again")
                    continue
                if not state.is_legal_action(candidate_action):
                    print("illegal move, try again")
                    continue
                return candidate_action
            print("bad format, try again")
